import { Orb, VARIANTS, type OrbLook } from "@/components/ui/thinking-orbs";

const looks = Object.entries(VARIANTS).flatMap(([state, variants]) =>
  variants.map((variant) => ({ state, variant }) as OrbLook),
);

export default function ThinkingOrbsDemo() {
  return <div className="orb-demo-grid">
    {looks.map((look) => <div key={`${look.state}-${look.variant}`} className="orb-demo-item">
      <Orb {...look} size={48} />
      <span className="orb-demo-label">{look.state}{look.variant !== "default" && ` · ${look.variant}`}</span>
    </div>)}
  </div>;
}
