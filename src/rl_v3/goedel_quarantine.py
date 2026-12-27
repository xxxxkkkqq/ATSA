# SPDX-License-Identifier: Apache-2.0

"""Approved one-way change of the physical SFT exclusions within the V7/R14 curriculum."""

from src.rl_v3.general_replay import GeneralReplayFilter


# Bind the full before/after manifests, including all corpus, reference, rule and
# exclusion checksums. An ordinary resume accepts only its own saved digest.
PARENT_SHA256 = "443832e3a469338a747f7da7f3bbf545897b56613814555db5d80903c874cefa"
CONTENT_SHA256 = "e1be540570cfebde4700368896295fd2cb3c55f54a0a2d782c147e77a0ea7829"


class GoedelReplayFilter(GeneralReplayFilter):
    def verify_quarantine(self, parent: GeneralReplayFilter) -> None:
        if parent.content_sha256 != PARENT_SHA256 or self.content_sha256 != CONTENT_SHA256:
            raise ValueError("expected the approved Goedel quarantine and its exact parent")
        self._verified_parent = parent.content_sha256
