# Five visually grounded TEP phases

The original annotation described a TAPP repair in seven phases (peritoneal flap incision, flap dissection, flap closure and so on), but the videos show a totally extraperitoneal (TEP) repair: a balloon or blunt dissection opens the preperitoneal space, there is no peritoneal flap, and the procedure ends with desufflation over the mesh rather than suturing. All 15 surgeries were re-annotated from their 1 fps frames into five phases (**Access**, **Preperitoneal dissection**, **Hernia sac dissection**, **Mesh placement**, **Exit**), keeping only distinctions that the frames make visible and dropping merge schemes.

## Considered Options

- Keep the seven TAPP phases: rejected because three of them (flap incision, flap dissection, flap closure) describe events that never appear in the videos, so prompts and labels described things the models cannot see.
- Keep the seven phases and only evaluate merged schemes: dropped because it left one ground truth with several partial views of it instead of one set of phases that fits the data.

## Consequences

- Phase boundaries were placed by inspecting frames around each transition; the **Preperitoneal dissection** to **Hernia sac dissection** boundary is the least certain, while mesh entry, access and exit are tied to unambiguous visual events.
- The zero-shot prompts and the phase definitions were written after viewing frames from the evaluated surgeries, so zero-shot leave-one-surgery-out scores are optimistic; the two **Test surgeries** give the unbiased estimate.
- Results from the seven-phase annotation are archived in `results/evaluation__v1/` and the old annotations in `assets/annotations/default__v1/`; they are not comparable with the new results.
