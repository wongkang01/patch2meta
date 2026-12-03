import { createFileRoute } from '@tanstack/react-router'
import { MethodPage } from '../features/method/MethodPage'

export const Route = createFileRoute('/method')({ component: MethodPage })
