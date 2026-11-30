# NIXL operations runtime

The optional `nixl_operations` library wraps an application-owned
`nixlAgent`. Build it with `-Dbuild_nixl_operations=true` and include
`nixl_operations_agent.h`.

Create the transports and any codecs on the core agent before attaching the
operations agent. Pass the core agent and a map from codec type to local
handle. An empty codec map supports plain READ and WRITE. The core agent
selects the transport. Registration and metadata exchange also use the core
agent. Attach before exchanging metadata so the operations protocol can
receive notifications.

The operations agent registers its host and device pools. Attachments check
each configured codec's registration on the payload pools it supports.
Codecs publish their alignment and granularity through backend parameters.

The wrapper borrows the core agent and codec handles. Release requests and
prepared lists before destroying the wrapper, then destroy the core agent.
Each request can be posted once. Reuse prepared lists to make fresh requests.
Poll `getXferStatus` to completion before releasing a posted request.

The default `op_xfer_t{}` lets the core merge adjacent pairs in a plain
prepared transfer. Set `op_xfer_t{.skipDescMerge = true}` to preserve those
pairs. A post-time notification overrides the creation-time notification
when present, including an empty message. Call `getNotifs` on the operations
agent to poll for application notifications.

## Symmetric compressed WRITE

Attach the operations agent on both peers before exchanging metadata and
use the same build on both sides. Configure UCX on each core agent
and supply the codec handles to the operations agent. Use the operation
list `{compress, op_xfer_t, decompress}`. Request creation checks every
codec step against the selected backend instance's `supported_ops`.
Codec pipelines preserve the selected descriptor pairs.

Alternative codecs receive their own parameters as newline-separated
`key=value` records. Keys must be nonempty and contain neither `=` nor
newlines. Values can contain `=` and must fit in a single record.

An encode failure sends the original chunk bytes. Successful WRITEs
complete after the target reports that decoding has finished. Enable
`captureTelemetry` on the encoding core agent to measure encoded chunks.
When driving progress from the application, poll notifications on both
peers.

If a payload send fails, the sender drains its outstanding work and
returns the transport error. The target can still be writing or decoding
earlier chunks. Destination reuse after a transport error requires
coordination outside this API.

## Symmetric compressed READ

Use the same operation list as for a symmetric WRITE. The responder
resolves the encoder against its local codec configuration and chooses a
transport for each payload WRITE, including raw fallback. Enable
`captureTelemetry` on the responder's core agent to measure encoded chunks.
The initiator completes after receiving and decoding the payload.

After a decode failure, the initiator drains its local work and waits for
the responder to acknowledge that its outstanding writes have drained.
When the responder application is idle, enable both its operations and
transport progress threads.

## One-sided compressed storage

Use `{compress, op_xfer_t}` to store data compressed and
`{op_xfer_t, decompress}` to read it back. The initiator runs the codec and
the core agent selects the transport for storage I/O. Only the initiator
needs an operations agent.

The stored extent must fit the header and all payloads at their aligned
offsets. Each descriptor's header is published after its payloads complete.
A completion notification is sent after all headers complete on WRITE or
after the result is decoded on READ. File I/O uses the core file backend.
The core notification path sends file completion notifications separately.

If the stored extent is too small, the request completes with
`NIXL_ERR_INVALID_PARAM`. Discard a stored object after a failed WRITE
because it may contain partial payloads. Use a reader and writer of the same
version. Telemetry counts the header and payload bytes moved, excluding
alignment gaps.

After invalidating remote storage metadata, release the old remote
descriptor lists and any unposted requests made from them. Reload peer
metadata and create fresh handles for the next transfer.

## Python

With `build_nixl_operations` enabled, create a core `nixl_agent` and
initialize its transport and codec backends before attaching
`nixl_operations_agent(nixl_operations_agent_config(agent=agent))`. By
default the Python wrapper supplies initialized backends that advertise
`supported_ops`. Use the configuration's `backends` argument to select codec
names explicitly. Keep registration and metadata exchange on the core
agent. Use the wrapper for transfers and polling.

A plain prepared transfer accepts `opXfer(skip_desc_merge=True)` as its
transfer step. Set `notif_msg=b""` at post to override a creation message
with an empty notification. Omit it to keep the creation message.

- [Symmetric WRITE and READ with UCX and NVCOMP](../examples/operations_two_peers.py)
- [One-sided NVCOMP storage WRITE and readback](../examples/service_storage_example.py)
  uses a host target by default. Pass `--memory-type vram` for a device
  target or `--memory-type file` with the GDS_MT backend and
  `NIXL_GDS_TEST_DIR` set to a GDS-capable filesystem.
