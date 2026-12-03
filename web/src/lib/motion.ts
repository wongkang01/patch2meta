import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import { Flip } from 'gsap/Flip'

gsap.registerPlugin(useGSAP, Flip)
gsap.config({ nullTargetWarn: false })

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Scales every duration: reduced motion keeps the same timelines but they land at once. */
export const pace = () => (reducedMotion() ? 0.001 : 1)

export { Flip, gsap, useGSAP }
