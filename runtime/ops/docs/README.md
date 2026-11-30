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
