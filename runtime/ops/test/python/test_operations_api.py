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

import gc
import time
import uuid
import weakref

import numpy as np
import pytest

from nixl import _bindings, nixl_agent, nixl_agent_config, nixl_thread_sync_t

ops_api = pytest.importorskip("nixl._operations_api")


def _agent():
    return nixl_agent(
        str(uuid.uuid4()),
        nixl_agent_config(
            backends=["UCX"],
            capture_telemetry=True,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        ),
    )


def _attach(agent, backends=None):
    return ops_api.nixl_operations_agent(
        ops_api.nixl_operations_agent_config(agent=agent, backends=backends)
    )


def _connect(left, right):
    assert left.add_remote_agent(right.get_agent_metadata()) == right.name.encode()
    assert right.add_remote_agent(left.get_agent_metadata()) == left.name.encode()


def _host_buffer(length, value):
    allocation = np.empty(length + 63, dtype=np.uint8)
    start = -allocation.ctypes.data % 64
    buf = allocation[start : start + length]
    buf.fill(value)
    return buf


def _register(agent, buf):
    return agent.register_memory([(buf.ctypes.data, buf.nbytes, 0, b"")], "DRAM")


def _mock_codec(agent, gate=None):
    params = {"alignment_bytes": "64", "granularity_bytes": "16"}
    if gate is not None:
        params["decode_gate"] = str(gate.ctypes.data)
    agent.create_backend("MOCK_CODEC", params)


def _wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for NIXL operations progress")
        time.sleep(0.001)


def _complete(initiator, request, peer=None, messages=None):
    def ready():
        if peer is not None:
            notifs = peer.get_new_notifs()
            if messages is not None:
                messages.extend(msg for values in notifs.values() for msg in values)
        status = initiator.check_xfer_state(request)
        assert status in ("PROC", "DONE")
        return status == "DONE"

    _wait_for(ready)


def test_plain_direct_and_prepared_transfer_with_core_only_peer():
    initiator, peer = _agent(), _agent()
    ops = _attach(initiator)
    source, destination = _host_buffer(128, 0x31), _host_buffer(128, 0x6A)
    source_reg = _register(initiator, source)
    dest_reg = _register(peer, destination)
    _connect(initiator, peer)

    request = ops.initialize_xfer(
        "WRITE", source_reg.trim(), dest_reg.trim(), peer.name
    )
    assert ops.transfer(request) in ("PROC", "DONE")
    _complete(ops, request)
    ops.release_xfer_handle(request)
    assert np.array_equal(source, destination)

    source.fill(0x42)
    strided = np.array([[source.ctypes.data, 64, 0, 64, 2]], dtype=np.uint64)
    local = ops.prep_xfer_dlist("", strided, "DRAM")
    strided = np.array([[destination.ctypes.data, 64, 0, 64, 2]], dtype=np.uint64)
    remote = ops.prep_xfer_dlist(peer.name, strided, "DRAM")
    request = ops.make_prepped_xfer(
        "READ", local, np.array([1], dtype=np.int32), remote, [1]
    )
    ops.release_dlist_handle(local)
    remote.release()
    assert ops.transfer(request) in ("PROC", "DONE")
    _complete(ops, request)
    request.release()
    assert np.all(source[:64] == 0x42)
    assert np.all(source[64:] == 0x31)


def test_operations_config_accepts_codec_names_only():
    agent = _agent()
    with pytest.raises(ValueError, match="does not advertise codec operations"):
        _attach(agent, ["UCX"])
    assert _attach(agent, []).get_new_notifs(backends=["UCX"]) == {}

    _mock_codec(agent)
    assert "supported_ops" not in agent.get_plugin_params("MOCK_CODEC")
    assert (
        agent.get_backend_params("MOCK_CODEC")["supported_ops"]
        == "compress_lossless,decompress_lossless"
    )
    assert _attach(agent, ["MOCK_CODEC"]).get_new_notifs() == {}


@pytest.mark.parametrize("codec", [False, True], ids=["plain", "codec"])
@pytest.mark.parametrize("preserve", [False, True], ids=["default", "preserved"])
def test_prepared_transfer_step_merge(monkeypatch, codec, preserve):
    monkeypatch.setenv("NIXL_PLUGIN_UCX_SGL_ENABLE", "0")
    initiator, peer = _agent(), _agent()
    if codec:
        _mock_codec(initiator)
        _mock_codec(peer)
    sender = _attach(initiator)
    receiver = _attach(peer) if codec else None
    source, destination = _host_buffer(128, 0x31), _host_buffer(128, 0x6A)
    source[64:] = 0x42
    _register(initiator, source)
    _register(peer, destination)
    _connect(initiator, peer)

    def descriptors(base, buf):
        address = buf.ctypes.data
        return base.get_xfer_descs([(address, 64, 0), (address + 64, 64, 0)], "DRAM")

    local = sender.prep_xfer_dlist("", descriptors(initiator, source))
    remote = sender.prep_xfer_dlist(peer.name, descriptors(peer, destination))
    step = ops_api.opXfer(skip_desc_merge=True) if preserve else ops_api.opXfer()
    steps = [step]
    if codec:
        cfg = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"])
        steps = [
            ops_api.opElement(ops_api.opCompressLossless(), cfg),
            step,
            ops_api.opElement(ops_api.opDecompressLossless(), cfg),
        ]
    ids = [0, 1]
    request = sender.make_prepped_xfer("WRITE", local, ids, remote, ids, ops=steps)
    local.release()
    remote.release()
    assert sender.transfer(request) in ("PROC", "DONE")
    _complete(sender, request, receiver)
    telemetry = sender.get_xfer_telemetry(request)
    assert telemetry.descCount == (2 if codec or preserve else 1)
    # The mock encodes the 0x31 block into two bytes and preserves the second block's size.
    expected_bytes = 2 + source[64:].nbytes if codec else source.nbytes
    assert telemetry.totalBytes == expected_bytes
    assert np.array_equal(source, destination)
    request.release()


def test_write_stays_in_progress_while_peer_decode_is_held():
    initiator, peer = _agent(), _agent()
    gate = np.array([1], dtype=np.uint8)
    _mock_codec(initiator)
    _mock_codec(peer, gate)
    sender = _attach(initiator, ["MOCK_CODEC"])
    receiver = _attach(peer, ["MOCK_CODEC"])
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local_reg = _register(initiator, source)
    remote_reg = _register(peer, destination)
    _connect(initiator, peer)
    cfg = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"], {})
    operations = [
        ops_api.opElement(ops_api.opCompressLossless(), cfg),
        ops_api.opXfer(),
        ops_api.opElement(ops_api.opDecompressLossless(), cfg),
    ]
    request = sender.initialize_xfer(
        "WRITE",
        local_reg.trim(),
        remote_reg.trim(),
        peer.name,
        notif_msg=b"at creation",
        ops=operations,
    )
    assert sender.transfer(request, b"") == "PROC"
    messages = []

    def held():
        messages.extend(
            receiver.get_new_notifs(backends=["UCX"]).get(initiator.name, [])
        )
        assert sender.check_xfer_state(request) == "PROC"
        return gate[0] == 2

    try:
        _wait_for(held)
        assert not messages
        assert not np.array_equal(source, destination)
        assert sender.get_xfer_telemetry(request) is None
        with pytest.raises(_bindings.nixlRepostActiveError):
            sender.release_xfer_handle(request)
    finally:
        gate[0] = 0
        _complete(sender, request, receiver, messages)
    assert np.array_equal(source, destination)
    assert sender.get_xfer_telemetry(request).totalBytes == 2
    request.release()

    def notified():
        messages.extend(receiver.get_new_notifs().get(initiator.name, []))
        return bool(messages)

    _wait_for(notified)
    assert messages == [b""]
    assert receiver.get_new_notifs() == {}


def test_one_sided_storage_round_trip():
    initiator, peer = _agent(), _agent()
    _mock_codec(initiator)
    ops = _attach(initiator)
    plaintext, stored = _host_buffer(64, 0x31), _host_buffer(16384, 0x6A)
    local = _register(initiator, plaintext)
    remote = _register(peer, stored)
    _connect(initiator, peer)

    codec = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"], {})
    encode = ops_api.opElement(ops_api.opCompressLossless(), codec)
    decode = ops_api.opElement(ops_api.opDecompressLossless(), codec)
    for op, steps in (
        ("WRITE", [encode, ops_api.opXfer()]),
        ("READ", [ops_api.opXfer(), decode]),
    ):
        request = ops.initialize_xfer(
            op, local.trim(), remote.trim(), peer.name, ops=steps
        )
        if op == "READ":
            plaintext.fill(0x6A)
        assert ops.transfer(request) == "PROC"
        _complete(ops, request)
        assert 2 < ops.get_xfer_telemetry(request).totalBytes < stored.nbytes
        request.release()
    assert np.all(plaintext == 0x31)


@pytest.mark.parametrize("use_operations", [False, True], ids=["core", "operations"])
def test_empty_creation_and_post_notifications(use_operations):
    initiator, peer = _agent(), _agent()
    sender = _attach(initiator) if use_operations else initiator
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(initiator, source).trim()
    remote = _register(peer, destination).trim()
    _connect(initiator, peer)
    local_list = sender.prep_xfer_dlist("", local)
    remote_list = sender.prep_xfer_dlist(peer.name, remote)
    try:
        for prepare, create, post, expected in (
            (False, {}, {}, []),
            (False, {"notif_msg": b""}, {}, [b""]),
            (True, {"notif_msg": b""}, {}, [b""]),
            (True, {"notif_msg": b"created"}, {}, [b"created"]),
            (False, {"notif_msg": b"replaced"}, {"notif_msg": b""}, [b""]),
            (True, {"notif_msg": b"replaced"}, {"notif_msg": b""}, [b""]),
        ):
            if prepare:
                request = sender.make_prepped_xfer(
                    "WRITE", local_list, [0], remote_list, [0], **create
                )
            else:
                request = sender.initialize_xfer(
                    "WRITE", local, remote, peer.name, **create
                )
            assert sender.transfer(request, **post) in ("PROC", "DONE")
            messages = []
            _complete(sender, request, peer, messages)
            request.release()

            def collect():
                messages.extend(peer.get_new_notifs().get(initiator.name, []))
                return len(messages) >= len(expected)

            _wait_for(collect)
            assert messages == expected
            assert peer.get_new_notifs() == {}
    finally:
        local_list.release()
        remote_list.release()
    assert np.array_equal(source, destination)


def test_transfer_and_prepared_handles_validate_kind_owner_and_release_state():
    initiator, peer = _agent(), _agent()
    ops = _attach(initiator)
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(initiator, source).trim()
    remote = _register(peer, destination).trim()
    _connect(initiator, peer)

    for owner, other in ((initiator, ops), (ops, initiator)):
        request = owner.initialize_xfer("WRITE", local, remote, peer.name)
        local_list = owner.prep_xfer_dlist("", local)
        remote_list = owner.prep_xfer_dlist(peer.name, remote)
        other_local = other.prep_xfer_dlist("", local)
        other_remote = other.prep_xfer_dlist(peer.name, remote)
        try:
            for method in (
                "transfer",
                "check_xfer_state",
                "get_xfer_telemetry",
                "release_xfer_handle",
            ):
                with pytest.raises(ValueError, match="different agent"):
                    getattr(other, method)(request)
                with pytest.raises(TypeError, match="Expected a nixl_xfer_handle"):
                    getattr(owner, method)(local_list)
            if other is initiator:
                for method in (
                    "estimate_xfer_cost",
                    "query_xfer_backend",
                    "get_xfer_trace_info",
                ):
                    with pytest.raises(ValueError, match="different agent"):
                        getattr(other, method)(request)
            with pytest.raises(ValueError, match="different agent"):
                other.release_dlist_handle(local_list)
            with pytest.raises(TypeError, match="Expected a nixl_prepped_dlist_handle"):
                owner.release_dlist_handle(request)
            for first, second in (
                (local_list, other_remote),
                (other_local, remote_list),
            ):
                with pytest.raises(ValueError, match="different agent"):
                    owner.make_prepped_xfer("WRITE", first, [0], second, [0])
            with pytest.raises(TypeError, match="Expected a nixl_prepped_dlist_handle"):
                owner.make_prepped_xfer("WRITE", request, [0], remote_list, [0])

            made = owner.make_prepped_xfer("WRITE", local_list, [0], remote_list, [0])
            owner.release_xfer_handle(made)
            owner.release_dlist_handle(local_list)
            with pytest.raises(ValueError, match="released"):
                owner.make_prepped_xfer("WRITE", local_list, [0], remote_list, [0])

            assert owner.transfer(request) in ("PROC", "DONE")
            _complete(owner, request)
            owner.release_xfer_handle(request)
            for method in ("transfer", "check_xfer_state", "get_xfer_telemetry"):
                with pytest.raises(ValueError, match="released"):
                    getattr(owner, method)(request)
            owner.release_xfer_handle(request)
            owner.release_dlist_handle(local_list)
        finally:
            request.release()
            local_list.release()
            remote_list.release()
            other_local.release()
            other_remote.release()


def test_operations_and_handles_keep_their_owners_alive():
    agent = _agent()
    peer = _agent()
    ops = _attach(agent)
    other = _attach(peer)
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(agent, source)
    remote = _register(peer, destination)
    _connect(agent, peer)
    base_ref, ops_ref = weakref.ref(agent), weakref.ref(ops)
    prepared = ops.prep_xfer_dlist("", local.trim())
    with pytest.raises(ValueError, match="different agent"):
        other.release_dlist_handle(prepared)

    del agent
    gc.collect()
    assert base_ref() is not None
    request = ops.initialize_xfer("WRITE", local.trim(), remote.trim(), peer.name)
    with pytest.raises(ValueError, match="different agent"):
        other.transfer(request)

    del ops
    gc.collect()
    owner = ops_ref()
    assert owner is not None
    assert owner.transfer(request) in ("PROC", "DONE")
    _complete(owner, request)
    assert np.array_equal(source, destination)
    request.release()
    prepared.release()
    del request, prepared, owner
    gc.collect()
    assert ops_ref() is None
    assert base_ref() is None


def test_native_operations_retains_a_temporary_config_and_core_agent():
    agent = _agent()
    ref = weakref.ref(agent.agent)
    native = ops_api._bindings.nixlOperationsAgent(
        ops_api._bindings.nixlOperationsAgentConfig(agent.agent)
    )
    del agent
    gc.collect()
    assert ref() is not None
    assert native.getNotifs({}) == {}
    del native
    gc.collect()
    assert ref() is None
