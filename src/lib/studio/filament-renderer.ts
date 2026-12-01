import { createLightScattering } from './light-scattering';

/** Soft, depth-graded filaments traced along the measured acoustic surface. */
const shader = /* wgsl */ `
struct View { extent: vec2f, cursor: f32, focus: f32 }
@group(0) @binding(0) var<uniform> view: View;

struct Varying {
    @builtin(position) position: vec4f,
    @location(0) local: vec2f,
    @location(1) halfLength: f32,
    @location(2) light: vec4f,
    @location(3) radius: f32,
    @location(4) @interpolate(flat) stream: u32
}

@vertex fn place(
    @builtin(vertex_index) i: u32,
    @location(0) geometry: vec4f,
    @location(1) material: vec3f,
    @location(2) tangent: vec2f
) -> Varying {
    let corners = array<vec2f, 6>(
        vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1),
        vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1)
    );
    let halfLength = length(tangent);
    let axis = tangent / max(halfLength, 0.0001);
    let direction = select(vec2f(1, 0), axis, halfLength > 0.0001);
    let normal = vec2f(-direction.y, direction.x);
    let depth = clamp(material.x, 0.0, 1.0);
    let radius = max(0.1, geometry.z);
    let fringe = 1.0 + radius * (3.4 + 1.8 * (1.0 - depth));
    let local = corners[i] * vec2f(halfLength + fringe, fringe);
    let p = (geometry.xy + direction * local.x + normal * local.y) / view.extent;
    let delta = (material.z - view.cursor) / 0.034;
    let cursorLight = select(0.0, exp(-0.5 * delta * delta), view.cursor >= 0.0);
    // Color belongs to a measured stream even when a different stream has focus.
    let stream = floor(material.y / 2.0);
    let warmth = clamp(material.y - 2.0 * stream, 0.0, 1.0);
    let focus = select(0.88, 1.05, stream == view.focus);
    let light = vec4f(clamp(geometry.w * focus, 0.0, 1.0), depth, warmth, cursorLight);
    return Varying(vec4f(2.0 * p.x - 1.0, 1.0 - 2.0 * p.y, 0.0, 1.0), local, halfLength, light, radius, u32(stream));
}

@fragment fn scatter(v: Varying) -> @location(0) vec4f {
    // An anisotropic Gaussian around a finite strand. Distant folds lose focus
    // and chroma; the selected acoustic frame contributes a narrow sweep of light.
    let distance = select(length(v.local), abs(v.local.y), v.halfLength > 0.0001);
    // Adjacent line segments share their endpoint contribution. This prevents a
    // brighter crosswise seam at each subdivision of a continuous filament.
    let aa = max(0.35, 0.5 * fwidth(v.local.x));
    let window = select(1.0, 1.0 - smoothstep(-aa, aa, abs(v.local.x) - v.halfLength), v.halfLength > 0.0001);
    let density = v.light.x;
    let depth = v.light.y;
    let warm = v.light.z;
    let cursor = v.light.w;
    let width = max(0.30, v.radius * (0.74 + 0.62 * (1.0 - depth)));
    let radial = distance / width;
    let core = exp(-1.18 * radial * radial);
    let haze = exp(-0.13 * radial * radial);
    var far = vec3f(0.25, 0.33, 0.29);
    var near = mix(vec3f(0.64, 0.72, 0.61), vec3f(1.0, 0.83, 0.60), smoothstep(0.25, 0.78, warm));
    if v.stream == 1u {
        far = vec3f(0.09, 0.31, 0.33);
        near = mix(vec3f(0.31, 0.64, 0.62), vec3f(0.64, 0.91, 0.84), warm);
    }
    if v.stream == 2u {
        far = vec3f(0.23, 0.24, 0.38);
        near = mix(vec3f(0.47, 0.48, 0.68), vec3f(0.81, 0.74, 0.91), warm);
    }
    let pigment = mix(far, near, smoothstep(0.04, 0.85, 0.52 * depth + 0.42 * density + 0.12 * warm));
    let transmission = density * (0.56 + 0.40 * depth) * (1.0 + 0.32 * cursor);
    let emission = clamp(window * transmission * (0.98 * core + 0.105 * haze), 0.0, 0.97);
    return vec4f(pigment * emission, emission);
}`;

export interface FilamentRenderer {
	draw(stamps: Float32Array, width: number, height: number, dpr: number, cursor: number, focus: number): boolean;
	dispose(): void;
}

export function createFilamentRenderer(canvas: HTMLCanvasElement, repaint: () => void): FilamentRenderer {
	let device: GPUDevice | undefined;
	let target: GPUCanvasContext | null = null;
	let pipeline: GPURenderPipeline | undefined;
	let bindings: GPUBindGroup | undefined;
	let scattering: Awaited<ReturnType<typeof createLightScattering>> | undefined;
	let uniform: GPUBuffer | undefined;
	let buffer: GPUBuffer | undefined;
	let previous: Float32Array | null = null;
	let previousCursor = -2;
	let previousFocus = -1;
	let capacity = 0;
	let closed = false;

	async function initialize() {
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'low-power' });
		if (!adapter || closed) return;
		const gpu = await adapter.requestDevice();
		if (closed) {
			gpu.destroy();
			return;
		}
		device = gpu;
		target = canvas.getContext('webgpu');
		if (!target) {
			gpu.destroy();
			return;
		}
		const format = navigator.gpu.getPreferredCanvasFormat();
		target.configure({ device: gpu, format, alphaMode: 'premultiplied' });
		const module = gpu.createShaderModule({ code: shader });
		const blend: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
		const [program, opticalPass] = await Promise.all([gpu.createRenderPipelineAsync({
			layout: 'auto',
			vertex: {
				module,
				entryPoint: 'place',
				buffers: [{
					arrayStride: 36,
					stepMode: 'instance',
					attributes: [
						{ shaderLocation: 0, offset: 0, format: 'float32x4' },
						{ shaderLocation: 1, offset: 16, format: 'float32x3' },
						{ shaderLocation: 2, offset: 28, format: 'float32x2' }
					]
				}]
			},
			fragment: {
				module,
				entryPoint: 'scatter',
				targets: [{ format, blend: { color: blend, alpha: blend } }]
			}
		}), createLightScattering(gpu, format)]);
		if (closed) return;
		scattering = opticalPass;
		uniform = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		bindings = gpu.createBindGroup({
			layout: program.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: uniform } }]
		});
		pipeline = program;
		void gpu.lost.then(() => {
			pipeline = undefined;
			canvas.style.visibility = 'hidden';
			if (!closed) repaint();
		});
		repaint();
	}
	void initialize().catch(() => {
		canvas.style.visibility = 'hidden';
		device?.destroy();
		if (!closed) repaint();
	});
	return {
		draw(stamps, width, height, dpr, cursor, focus) {
			if (closed || !pipeline || !target || !uniform || !device || !bindings || !scattering) return false;
			const w = Math.round(width * dpr);
			const h = Math.round(height * dpr);
			// The geometry stays resident while playback moves the optical highlight.
			if (stamps === previous && cursor === previousCursor && focus === previousFocus && canvas.width === w && canvas.height === h) return true;
			if (canvas.width !== w) canvas.width = w;
			if (canvas.height !== h) canvas.height = h;
			if (!buffer || capacity < stamps.byteLength) {
				buffer?.destroy();
				capacity = Math.max(16, stamps.byteLength);
				buffer = device.createBuffer({ size: capacity, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
				previous = null;
			}
			if (stamps !== previous) {
				if (stamps.length) {
					device.queue.writeBuffer(buffer, 0, stamps.buffer, stamps.byteOffset, stamps.byteLength);
				}
				previous = stamps;
			}
			device.queue.writeBuffer(uniform, 0, Float32Array.of(width, height, cursor, focus));
			const encoder = device.createCommandEncoder();
			const pass = encoder.beginRenderPass({ colorAttachments: [{
				view: scattering.source(w, h),
				clearValue: { r: 0, g: 0, b: 0, a: 0 },
				loadOp: 'clear',
				storeOp: 'store'
			}] });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindings);
			pass.setVertexBuffer(0, buffer);
			pass.draw(6, stamps.length / 9);
			pass.end();
			scattering.composite(encoder, target.getCurrentTexture().createView());
			device.queue.submit([encoder.finish()]);
			canvas.style.visibility = 'visible';
			canvas.dataset.renderer = 'webgpu';
			previousCursor = cursor;
			previousFocus = focus;
			return true;
		},
		dispose() {
			closed = true;
			buffer?.destroy();
			uniform?.destroy();
			scattering?.dispose();
			target?.unconfigure();
			device?.destroy();
			previous = null;
		}
	};
}
