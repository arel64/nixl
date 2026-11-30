# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Sequence
from typing import Optional, Union

import numpy as np

from . import _bindings as nixlBind  # type: ignore
from ._api import (
    _check_handle_owner,
    _handle_value,
    nixl_agent,
    nixl_prepped_dlist_handle,
    nixl_xfer_handle,
)
from .logging import get_logger

logger = get_logger(__name__)

_bindings = nixlBind._operations_bindings
opXfer = _bindings.opXfer
opCompressLossless = _bindings.opCompressLossless
opDecompressLossless = _bindings.opDecompressLossless
opCompressLossy = _bindings.opCompressLossy
opDecompressLossy = _bindings.opDecompressLossy
opElement = _bindings.opElement
backendSpecificCfg = _bindings.backendSpecificCfg

__all__ = [
    "nixl_operations_agent",
    "nixl_operations_agent_config",
    "opXfer",
    "opCompressLossless",
    "opDecompressLossless",
    "opCompressLossy",
    "opDecompressLossy",
    "opElement",
    "backendSpecificCfg",
]


class nixl_operations_agent_config:
    """Configure operations on an existing nixl_agent.

    By default the wrapper uses initialized backends that advertise codec
    operations. Pass codec backend names in `backends` to select a subset.
    Enable thread-safe core synchronization before using an operations
    progress thread.
    """

    def __init__(
        self,
        agent: nixl_agent,
        enable_prog_thread: bool = False,
        backends: Optional[Sequence[str]] = None,
    ):
        self.agent = agent
        self.enable_prog_thread = enable_prog_thread
        self.backends = None if backends is None else tuple(backends)


class nixl_operations_agent:
    """Run operation lists using backends owned by an existing nixl_agent.

    Create the codec backends before attaching this wrapper and registering
    buffers. Exchange metadata through the core agent and poll transfer status
    and notifications through this wrapper. Requests and prepared lists retain
    their owning wrapper. Keep buffers and registrations alive until requests
    finish and release the handles before tearing down the agents.
    """

    def __init__(self, config: nixl_operations_agent_config):
        self._base_agent = config.agent
        available = self._base_agent.backends
        names = available if config.backends is None else config.backends
        codecs = {}
        for name in names:
            handle = available[name]
            if "supported_ops" in self._base_agent.get_backend_params(name):
                codecs[name] = handle
            elif config.backends is not None:
                raise ValueError(
                    f"Backend {name!r} does not advertise codec operations"
                )
        native = _bindings.nixlOperationsAgentConfig(
            self._base_agent.agent, config.enable_prog_thread, codecs
        )
        self.agent = _bindings.nixlOperationsAgent(native)
        self.notifs: dict[str, list[bytes]] = {}
        self._leaked_xfer_handles: list[int] = []

    def __del__(self):
        for handle in getattr(self, "_leaked_xfer_handles", ()):
            try:
                self.agent.releaseXferReq(handle)
            except Exception as error:
                logger.error(
                    "Could not release abandoned operations request: %s", error
                )

    def _backend_handles(self, backends: Sequence[str]) -> list[int]:
        return [self._base_agent.backends[name] for name in backends]

    def prep_xfer_dlist(
        self,
        agent_name: str,
        xfer_list,
        mem_type: Optional[str] = None,
    ) -> nixl_prepped_dlist_handle:
        """Prepare local, remote, loopback, or strided descriptors for reuse."""
        if agent_name in ("NIXL_INIT_AGENT", ""):
            agent_name = nixlBind.NIXL_INIT_AGENT
        if (
            isinstance(xfer_list, np.ndarray)
            and xfer_list.ndim == 2
            and xfer_list.shape[1] == 5
        ):
            if mem_type is None:
                raise ValueError("Please specify a mem type for strided descriptors")
            handle = self.agent.prepXferDlist(
                agent_name, self._base_agent.nixl_mems[mem_type], xfer_list
            )
        else:
            descs = self._base_agent.get_xfer_descs(xfer_list, mem_type)
            handle = self.agent.prepXferDlist(agent_name, descs)
        return nixl_prepped_dlist_handle(self, handle)

    def make_prepped_xfer(
        self,
        operation: str,
        local_xfer_side: nixl_prepped_dlist_handle,
        local_indices: Union[Sequence[int], np.ndarray],
        remote_xfer_side: nixl_prepped_dlist_handle,
        remote_indices: Union[Sequence[int], np.ndarray],
        notif_msg: Optional[bytes] = None,
        ops: Optional[Sequence] = None,
        custom_param: bytes = b"",
    ) -> nixl_xfer_handle:
        """Create a request for selected descriptors and an optional operation list.

        custom_param carries opaque bytes for the local transport.
        """
        handle = self.agent.makeXferReq(
            self._base_agent.nixl_ops[operation],
            _handle_value(self, local_xfer_side, nixl_prepped_dlist_handle),
            local_indices,
            _handle_value(self, remote_xfer_side, nixl_prepped_dlist_handle),
            remote_indices,
            notif_msg,
            ops,
            custom_param,
        )
        return nixl_xfer_handle(self, handle)

    def initialize_xfer(
        self,
        operation: str,
        local_descs: nixlBind.nixlXferDList,
        remote_descs: nixlBind.nixlXferDList,
        remote_agent: str,
        notif_msg: Optional[bytes] = None,
        ops: Optional[Sequence] = None,
        custom_param: bytes = b"",
    ) -> nixl_xfer_handle:
        """Create a request directly. Omitting ops selects a plain transfer.

        custom_param carries opaque bytes for the local transport.
        """
        handle = self.agent.createXferReq(
            self._base_agent.nixl_ops[operation],
            local_descs,
            remote_descs,
            remote_agent,
            notif_msg,
            ops,
            custom_param,
        )
        return nixl_xfer_handle(self, handle)

    @staticmethod
    def _status_name(status) -> str:
        if status == nixlBind.NIXL_SUCCESS:
            return "DONE"
        if status == nixlBind.NIXL_IN_PROG:
            return "PROC"
        return "ERR"

    def transfer(
        self, handle: nixl_xfer_handle, notif_msg: Optional[bytes] = None
    ) -> str:
        """Post the request once.

        None keeps the request notification. Use b"" to send an empty message.
        """
        status = self.agent.postXferReq(
            _handle_value(self, handle, nixl_xfer_handle), notif_msg
        )
        return self._status_name(status)

    def check_xfer_state(self, handle: nixl_xfer_handle) -> str:
        """Progress and check the request, including any peer-side decode."""
        status = self.agent.getXferStatus(_handle_value(self, handle, nixl_xfer_handle))
        return self._status_name(status)

    def get_xfer_telemetry(
        self, handle: nixl_xfer_handle
    ) -> Optional[nixlBind.nixlXferTelemetry]:
        """Return transfer timing and wire bytes on success, or None while pending."""
        return self.agent.getXferTelemetry(
            _handle_value(self, handle, nixl_xfer_handle)
        )

    def release_xfer_handle(self, handle: nixl_xfer_handle):
        """Release a request after it finishes, or release an unposted request."""
        _check_handle_owner(self, handle, nixl_xfer_handle)
        handle.release()

    def release_dlist_handle(self, handle: nixl_prepped_dlist_handle):
        """Release a prepared list. Requests made from it retain their descriptors."""
        _check_handle_owner(self, handle, nixl_prepped_dlist_handle)
        handle.release()

    def get_new_notifs(self, backends: Sequence[str] = ()) -> dict[str, list[bytes]]:
        """Progress incoming operations and return new application notifications."""
        return self.agent.getNotifs({}, self._backend_handles(backends))

    def update_notifs(self, backends: Sequence[str] = ()) -> dict[str, list[bytes]]:
        """Collect application notifications while retaining unhandled messages."""
        self.notifs = self.agent.getNotifs(self.notifs, self._backend_handles(backends))
        return self.notifs

    def check_remote_xfer_done(
        self,
        remote_agent_name: str,
        lookup_tag: bytes,
        backends: Sequence[str] = (),
        tag_is_prefix: bool = True,
    ) -> bool:
        """Progress incoming operations and consume one matching notification."""
        self.update_notifs(backends)
        messages = self.notifs.get(remote_agent_name, [])
        for idx, msg in enumerate(messages):
            matches = msg.startswith(lookup_tag) if tag_is_prefix else lookup_tag in msg
            if matches:
                del messages[idx]
                return True
        return False
