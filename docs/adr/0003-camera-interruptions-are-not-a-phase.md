# Camera interruptions are not a phase

During a surgery the camera is repeatedly pulled out to clean the lens, withdrawn into a port, or pressed against tissue. In the test surgeries these views were predicted as **Access** for up to two minutes, because Access is the only mid-video phase whose training frames show ports and the outside of the patient. We treat these spans as **Camera interruptions**: a state that runs alongside the phase, not a sixth phase. The ground-truth phase carries on through them, and an online system holds the last phase while one lasts.

## Considered Options

- A "no activity" phase, as in the original seven-phase annotation: rejected because it breaks the rule that the five phases occur in a fixed order, at most once each, which is the strongest prior available against **False switches**. It would also label the same outside-the-body image as different phases depending only on when it occurs.

## Consequences

- Phases only ever move forward, so the online decoder may forbid backward transitions.
- Identical outside-the-body frames belong to **Access** at the start, to **Exit** at the end, and to whatever phase is in progress in between; only the frames before and after tell them apart.
