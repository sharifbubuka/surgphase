# Demo frontend

Single-page UI for the online phase recognition demo (Vite, React, TypeScript, Tailwind CSS, shadcn/ui).
It plays a test surgery or an uploaded video and shows what the backend recognizes at 1 fps, using only past frames.

Requires Node 22 and pnpm.

```sh
pnpm install
pnpm build        # writes dist/, which `uv run poe demo` serves at http://127.0.0.1:8010
pnpm dev          # development server on http://localhost:5173, forwards /api to the backend on port 8010
```

Add components with `pnpm dlx shadcn@latest add <component>`.
