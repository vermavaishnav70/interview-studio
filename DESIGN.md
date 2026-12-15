# Interview Studio Design System

## World

Quiet Practice is a calm, minimal interview workspace. It uses cool neutral surfaces, professional navy, restrained blue accents, and success green. The interface emphasizes confidence and low cognitive load rather than decorative visual cues.

## Color

- `--ink`: `#0f172a` for primary text and strong data.
- `--ground`: `#f8fafc` for the application background.
- `--paper`: `#ffffff` for panels and fields.
- `--line`: `#e2e8f0` for structural rules.
- `--muted`: `#475569` for supporting text.
- `--sage`: `#2563eb` for selection and active cues.
- `--sage-soft`: `#eff6ff` for quiet emphasis and active states.
- `--sage-dark`: `#1e3a5f` for primary actions.
- `--success`: `#16a34a` for completed or healthy states.
- `--danger`: `#dc2626` for errors.

## Typography

Use Source Sans 3 for interface copy and Lexend for headings, labels, controls, and status. Headings are 600–700 weight with restrained tracking. Functional text remains at 12px or larger.

## Layout

- A compact 64px charcoal rail carries global navigation.
- The setup view uses a quiet neutral page with a slim right-side preparation panel.
- Circular letter markers (`A`, `B`) identify preparation stages.
- Sage surfaces represent primary actions and completed states.
- Interview and report layouts preserve familiar controls and content hierarchy.

## Components

- Buttons use 44px minimum height, 8px radii, and restrained borders.
- Text fields use 48px minimum height and a sage focus ring.
- Cards use 1px structural borders and soft 12px radii.
- State chips are compact, labeled, and restrained.
- Wayfinding cues identify a current stage, next action, or completed state.

## Motion

Use short, low-displacement transitions only. Honor `prefers-reduced-motion` and keep transcript scrolling interruptible.

## Responsive Behavior

At 820px and below, the rail compresses and the setup becomes a single column. At 560px and below, rail controls remain 44px, page headings reflow, and report sections stack.
