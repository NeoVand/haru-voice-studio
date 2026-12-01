/** Output timing on the AudioContext clock, in seconds. Every PCM block plays at its native rate. */
export interface PlaybackHealth {
	bufferMs: number;
	gaps: number;
	lastGapMs: number;
}

export class PlayoutClock {
	private end = 0;
	private previousArrival: number | null = null;
	private intervalsSeen = 0;
	private interval = 0;
	private jitter = 0;
	private previousQuiet = true;
	private gaps = 0;
	private lastGapMs = 0;

	schedule(now: number, duration: number, rms: number) {
		const guard = 0.015;
		if (this.previousArrival !== null) {
			// A suspended tab or a single long GPU stall should not inflate the delay of an entire call.
			const elapsed = Math.min(4 * duration, Math.max(0, now - this.previousArrival));
			this.intervalsSeen++;
			// Frame 1 is emitted before microphone capture. Its first interval includes waiting
			// for an entire microphone block, and cannot estimate steady-state production.
			// The second dispatch may also compile a first-use GPU kernel.
			if (this.intervalsSeen > 2 || (this.intervalsSeen === 2 && elapsed <= 2.5 * duration)) {
				const difference = elapsed - this.interval;
				this.interval += 0.18 * difference;
				this.jitter += 0.16 * (Math.abs(difference) - this.jitter);
			}
		} else {
			this.interval = duration;
		}
		const deficit = Math.max(0, this.interval - duration);
		// Budget for the next short phrase using the measured production rate. Fast GPUs only
		// need a small jitter reserve. Slow ones can build more lead while Haru is quiet.
		const startupReserve = this.intervalsSeen < 4 ? 0.22 : 0.14;
		const timingMargin = 3 * this.jitter + Math.min(0.10, 12 * deficit);
		const reserve = Math.min(1.25, Math.max(startupReserve, 0.14 + timingMargin + 13 * deficit));
		const quiet = rms < 0.001; // −60 dBFS, well below ordinary voiced speech
		const starved = this.previousArrival !== null && now + guard > this.end + 0.005;
		// A full 133 ms quiet block is a natural place to rebuild headroom, even if
		// the next block begins a word. Waiting for a second quiet block can miss breaths.
		const replenish = this.previousArrival === null || this.previousQuiet || quiet || starved;
		const start = Math.max(this.end, now + (replenish ? reserve : guard));
		if (starved && !this.previousQuiet && !quiet) {
			this.gaps++;
			this.lastGapMs = Math.round((start - this.end) * 1000);
		}
		this.end = start + duration;
		this.previousArrival = now;
		this.previousQuiet = quiet;
		const health: PlaybackHealth = {
			bufferMs: Math.round(1000 * (this.end - now)),
			gaps: this.gaps,
			lastGapMs: this.lastGapMs
		};
		return { start, health };
	}
}
