import { type RefObject, useEffect, useRef } from 'react'
import { gsap, pace, reducedMotion, useGSAP } from '../../lib/motion'

const SEEN = 'p2m-reveal-seen'

function firstVisit(): boolean {
  try {
    if (sessionStorage.getItem(SEEN)) return false
    sessionStorage.setItem(SEEN, '1')
    return true
  } catch {
    return false
  }
}

/**
 * The "patch day forecast -> pro reality" timeline for everything marked data-rv inside `scope`:
 * actual bars grow out of the before tick, forecasts dim to a reference, verdicts and actual numbers
 * appear, then the scores and the missed movers. It is paused and driven three ways: `revealed` plays or
 * reverses it, the slider scrubs it, and the first scored patch of a session plays it once by itself.
 *
 * `key` rebuilds the timeline when the rows change (patch, model, lens); it lands on the current state
 * without replaying.
 */
export function useReveal(scope: RefObject<HTMLElement | null>, key: string, enabled: boolean, revealed: boolean) {
  const timeline = useRef<gsap.core.Timeline | null>(null)
  const slider = useRef<HTMLInputElement | null>(null)
  const wanted = useRef(revealed)
  wanted.current = revealed
  const autoplay = useRef(false)
  const lastPatch = useRef('')

  useGSAP(
    () => {
      timeline.current = null
      if (!enabled) return
      const q = gsap.utils.selector(scope)
      const k = pace()
      const tl = gsap.timeline({
        paused: true,
        onUpdate: () => {
          if (slider.current) slider.current.value = String(tl.progress())
        },
      })
      tl.to(q('[data-rv="label-forecast"]'), { autoAlpha: 0, y: -6, duration: 0.2 * k }, 0)
        .fromTo(q('[data-rv="label-reality"]'), { autoAlpha: 0, y: 6 }, { autoAlpha: 1, y: 0, duration: 0.2 * k }, 0)
        .fromTo(q('[data-rv="actual"]'), { scaleX: 0 }, { scaleX: 1, duration: 0.5 * k, ease: 'power3.out', stagger: 0.02 * k }, 0.1 * k)
        .to(q('[data-rv="forecast"]'), { opacity: 0.5, duration: 0.3 * k }, 0.1 * k)
        .fromTo(
          q('[data-rv="verdict"]'),
          { autoAlpha: 0, scale: 0.6 },
          { autoAlpha: 1, scale: 1, duration: 0.18 * k, ease: 'back.out(2)', stagger: 0.02 * k },
          0.65 * k,
        )
        .fromTo(q('[data-rv="num"]'), { autoAlpha: 0 }, { autoAlpha: 1, duration: 0.3 * k, stagger: 0.015 * k }, 0.65 * k)
        .fromTo(q('[data-rv="late"]'), { autoAlpha: 0, y: 8 }, { autoAlpha: 1, y: 0, duration: 0.35 * k, stagger: 0.04 * k }, 1.1 * k)
      timeline.current = tl

      autoplay.current = wanted.current && !reducedMotion() && firstVisit()
      tl.progress(wanted.current && !autoplay.current ? 1 : 0)

      // Rows of a new patch step in; a model or lens switch keeps them in place (Flip moves them).
      const patch = key.split('|')[0] ?? ''
      if (lastPatch.current && lastPatch.current !== patch && !reducedMotion())
        gsap.from(q('[data-row]'), { opacity: 0, y: 6, duration: 0.25, stagger: 0.012, clearProps: 'opacity,transform' })
      lastPatch.current = patch
    },
    { scope, dependencies: [key, enabled], revertOnUpdate: true },
  )

  useEffect(() => {
    const tl = timeline.current
    if (!tl) return
    if (autoplay.current) {
      autoplay.current = false
      const start = gsap.delayedCall(0.6, () => tl.play())
      return () => void start.kill()
    }
    if (revealed) tl.play()
    else tl.reverse()
  }, [revealed, key, enabled])

  return {
    slider,
    /** Drag: show the timeline at `progress` without committing to a state. */
    scrub: (progress: number) => timeline.current?.pause().progress(progress),
    /** Release: finish towards the nearer end. */
    settle: (toReality: boolean) => (toReality ? timeline.current?.play() : timeline.current?.reverse()),
  }
}
