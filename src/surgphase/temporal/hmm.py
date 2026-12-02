from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from surgphase.config import UNLABELLED


def _normalize_rows(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=-1, keepdims=True)
    uniform = np.full_like(counts, 1 / counts.shape[-1], dtype=float)
    return np.divide(counts, totals, out=uniform, where=totals > 0)


@dataclass(frozen=True)
class PhaseHMM:
    transition: np.ndarray
    initial: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(
        cls, label_sequences: Sequence[np.ndarray], num_phases: int, pseudocount: float
    ) -> "PhaseHMM":
        transitions = np.full((num_phases, num_phases), pseudocount, dtype=float)
        initial = np.full(num_phases, pseudocount, dtype=float)
        prior = np.full(num_phases, pseudocount, dtype=float)
        for labels in label_sequences:
            labels = np.asarray(labels, dtype=int)
            labelled = labels != UNLABELLED
            if not labelled.any():
                continue
            consecutive = labelled[:-1] & labelled[1:]
            np.add.at(transitions, (labels[:-1][consecutive], labels[1:][consecutive]), 1)
            initial[labels[labelled][0]] += 1
            prior += np.bincount(labels[labelled], minlength=num_phases)
        return cls(_normalize_rows(transitions), _normalize_rows(initial), _normalize_rows(prior))

    def left_to_right(self) -> "PhaseHMM":
        return PhaseHMM(_normalize_rows(np.triu(self.transition)), self.initial, self.prior)

    @property
    def num_phases(self) -> int:
        return len(self.prior)

    def _check(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[1] != self.num_phases:
            raise ValueError(
                f"expected probabilities of shape (T, {self.num_phases}), got {probabilities.shape}"
            )
        return probabilities

    def filter_step(
        self, belief: np.ndarray, probabilities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        epsilon = np.finfo(float).tiny
        log_belief = (
            np.log(belief + epsilon)
            + np.log(probabilities + epsilon)
            - np.log(self.prior + epsilon)
        )
        posterior = np.exp(log_belief - log_belief.max())
        posterior /= posterior.sum()
        return posterior, posterior @ self.transition

    def filter(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = self._check(probabilities)
        posteriors = np.empty_like(probabilities)
        belief = self.initial
        for t, frame in enumerate(probabilities):
            posteriors[t], belief = self.filter_step(belief, frame)
        return posteriors


def leave_one_out_hmms(
    label_sequences: Mapping[str, np.ndarray], num_phases: int, pseudocount: float
) -> dict[str, PhaseHMM]:
    return {
        held_out: PhaseHMM.fit(
            [labels for key, labels in label_sequences.items() if key != held_out],
            num_phases,
            pseudocount,
        )
        for held_out in label_sequences
    }
