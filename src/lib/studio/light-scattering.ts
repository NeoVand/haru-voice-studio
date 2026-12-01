/** A quarter-resolution separable blur preserves the strands while scattering their light into the surrounding air. */
const optics = /* wgsl */ `
struct Fragment { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn screen(@builtin(vertex_index) i: u32) -> Fragment {
    let corners = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    let p = corners[i];
    return Fragment(vec4f(p, 0, 1), vec2f(0.5, -0.5) * p + 0.5);
}
@group(0) @binding(0) var linearSampler: sampler;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var haze: texture_2d<f32>;

fn gaussian(uv: vec2f, direction: vec2f) -> vec4f {
    let step = direction / vec2f(textureDimensions(source));
    let a = step * 1.384615;
    let b = step * 3.230769;
    return 0.227027 * textureSample(source, linearSampler, uv)
        + 0.316216 * (textureSample(source, linearSampler, uv + a) + textureSample(source, linearSampler, uv - a))
        + 0.070270 * (textureSample(source, linearSampler, uv + b) + textureSample(source, linearSampler, uv - b));
}
@fragment fn horizontal(v: Fragment) -> @location(0) vec4f {
    return gaussian(v.uv, vec2f(5.8, 0));
}
@fragment fn vertical(v: Fragment) -> @location(0) vec4f {
    return gaussian(v.uv, vec2f(0, 1.45));
}
@fragment fn expose(v: Fragment) -> @location(0) vec4f {
    let detail = textureSample(source, linearSampler, v.uv);
    let diffuse = textureSample(haze, linearSampler, v.uv);
    let a = detail.a + (1.0 - detail.a) * 0.90 * diffuse.a;
    let rgb = detail.rgb + (1.0 - detail.a * 0.55) * 0.88 * diffuse.rgb;
    return vec4f(min(vec3f(a), rgb), a);
}`;

export async function createLightScattering(device: GPUDevice, format: GPUTextureFormat) {
	const module = device.createShaderModule({ code: optics });
	const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
	const programs = await Promise.all(['horizontal', 'vertical', 'expose'].map((entryPoint) =>
		device.createRenderPipelineAsync({
			label: 'Haru · ' + entryPoint,
			layout: 'auto',
			vertex: { module, entryPoint: 'screen' },
			fragment: { module, entryPoint, targets: [{ format }] }
		})
	));
	let textures: GPUTexture[] = [];
	let views: GPUTextureView[] = [];
	let groups: GPUBindGroup[] = [];

	function release() {
		for (const texture of textures) texture.destroy();
		textures = [];
		views = [];
		groups = [];
	}

	return {
		source(width: number, height: number) {
			if (textures[0]?.width === width && textures[0].height === height) return views[0];
			release();
			textures = [1, 4, 4].map((divisor) => device.createTexture({
				size: [Math.ceil(width / divisor), Math.ceil(height / divisor)],
				format,
				usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
			}));
			views = textures.map((texture) => texture.createView());
			groups = programs.map((program, index) => {
				const entries: GPUBindGroupEntry[] = [
					{ binding: 0, resource: sampler },
					{ binding: 1, resource: views[index === 1 ? 1 : 0] }
				];
				if (index === 2) entries.push({ binding: 2, resource: views[2] });
				return device.createBindGroup({ layout: program.getBindGroupLayout(0), entries });
			});
			return views[0];
		},
		composite(encoder: GPUCommandEncoder, destination: GPUTextureView) {
			for (const [index, program] of programs.entries()) {
				const pass = encoder.beginRenderPass({ colorAttachments: [{
					view: index === 2 ? destination : views[index + 1],
					clearValue: { r: 0, g: 0, b: 0, a: 0 },
					loadOp: 'clear',
					storeOp: 'store'
				}] });
				pass.setPipeline(program);
				pass.setBindGroup(0, groups[index]);
				pass.draw(3);
				pass.end();
			}
		},
		dispose: release
	};
}
