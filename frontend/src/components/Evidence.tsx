import { useState, type ReactNode } from "react";

export function Evidence({ title, children }: { title: string; children: ReactNode }) {
  const [opened, setOpened] = useState(false);
  return (
    <details className="research-evidence" onToggle={event => {
      if (event.currentTarget.open) setOpened(true);
    }}>
      <summary>{title}</summary>
      {opened && <div className="evidence-body">{children}</div>}
    </details>
  );
}
