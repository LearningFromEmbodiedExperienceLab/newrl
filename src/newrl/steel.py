"""Steel scalar drive torques and per-world friction history."""

import torch
import warp as wp


@wp.kernel
def reconstruct_augmented_drive_torque(
    q_index: wp.array[wp.int32],
    dof_index: wp.array[wp.int32],
    target_index: wp.array[wp.int32],
    q: wp.array[wp.float32],
    qd: wp.array[wp.float32],
    qd_next: wp.array[wp.float32],
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
    stiffness: wp.array[wp.float32],
    damping: wp.array[wp.float32],
    effort_limit: wp.array[wp.float32],
    dt: float,
    torque: wp.array[wp.float32],
) -> None:
    row = wp.tid()
    dof = dof_index[row]
    ke = stiffness[dof]
    kd = damping[dof]
    result = float(0.0)  # noqa: UP018 - mutable Warp variable
    if (ke > 0.0 or kd > 0.0) and (ke * dt * dt + kd * dt > 0.0):
        velocity = qd[dof]
        explicit = -(
            ke * (q[q_index[row]] - target_q[target_index[row]] + dt * velocity)
            + kd * (velocity - target_qd[dof])
        )
        limit = effort_limit[dof]
        if limit > 0.0:
            explicit = wp.clamp(explicit, -limit, limit)
        result = explicit - (dt * ke + kd) * (qd_next[dof] - velocity)
    torque[dof] = result


class PatchHistory:
    """Translate Steel's global, sorted patch table to independent world checkpoints.

    Only the two anchors of a region can carry history. Keep their sorted order
    for matching ties, and give each region a local owner ID. Newton 1.9's private
    patch layout is confined here. Packing only runs on explicit checkpoints.
    """

    def __init__(self, model, patches):
        self.worlds = model.world_count
        self.bodies = model.body_count
        self.capacity = patches.capacity
        self.q = wp.to_torch(patches.previous_q).view(self.worlds, -1, 7)
        frame = patches.previous
        self.keys = wp.to_torch(frame.keys)[:self.capacity]
        self.indices = wp.to_torch(frame.indices)[:self.capacity]
        self.fields = {
            name: wp.to_torch(getattr(frame, name))
            for name in (
                "normal", "displacement", "mu", "body_a", "body_b", "owner",
                "shape_a", "shape_b", "anchor_a", "anchor_b", "surface_a",
                "surface_b", "valid", "tangent_impulse",
            )
        }
        self.body_start = wp.to_torch(model.body_world_start)[:self.worlds]
        self.shape_start = wp.to_torch(model.shape_world_start)[:self.worlds]
        # Global terrain follows the replicated shapes. Its absolute IDs
        # change when a planner tiles a checkpoint into a larger batch.
        self.terrain_start = wp.to_torch(model.shape_world_start)[self.worlds]
        self.body_world = wp.to_torch(model.body_world)
        self.slots = 128  # Stable across batch sizes for checkpoint tiling.
        self.views = {}

    def checkpoint_views(self):
        if not self.views:
            self.views["patch:q"] = self.q
            for name, value in self.fields.items():
                self.views["patch:" + name] = value.new_zeros(self.worlds, self.slots, *value.shape[1:])
        return self.views

    def pack(self):
        views = self.checkpoint_views()
        order = self.indices.long()
        live = order[self.fields["valid"][order].bool()]
        world = self.body_world[self.fields["body_a"][live].long()].long()
        rank = torch.arange(len(live), device=live.device)
        start = torch.full((self.worlds,), len(live), device=live.device, dtype=torch.long)
        start.scatter_reduce_(0, world, rank, reduce="amin")
        slot = rank - start[world]
        if (slot >= self.slots).any():
            raise RuntimeError("Steel patch checkpoint capacity exceeded")
        # The seed contact may itself have no anchor. Only owner equality
        # matters, so name each region after its first live slot.
        owner = self.fields["owner"][live].long()
        first = torch.full_like(order, self.slots)
        first.scatter_reduce_(0, owner, slot, reduce="amin")
        for name, value in self.fields.items():
            data = value[live]
            if name == "owner":
                data = first[owner].int()
            elif name.startswith("body_"):
                data = torch.where(data >= 0, data - self.body_start[world], data)
            elif name.startswith("shape_"):
                body = self.fields["body_" + name[-1]][live]
                data = data - torch.where(body >= 0, self.shape_start[world], self.terrain_start)
            target = views["patch:" + name]
            target.zero_()
            target[world, slot] = data

    def restore(self):
        world, slot = self.views["patch:valid"].nonzero(as_tuple=True)
        count = len(world)
        if count > self.capacity:
            raise RuntimeError("Restored Steel anchors exceed the contact buffer")
        for name, target in self.fields.items():
            data = self.views["patch:" + name][world, slot]
            if name == "owner":
                data = data + (torch.arange(count, device=world.device) - slot).int()
            elif name.startswith("body_"):
                data = torch.where(data >= 0, data + self.body_start[world], data)
            elif name.startswith("shape_"):
                body = self.views["patch:body_" + name[-1]][world, slot]
                data = data + torch.where(body >= 0, self.shape_start[world], self.terrain_start)
            target[:count].copy_(data)
        self.fields["valid"][count:].zero_()
        a = self.fields["body_a"][:count].long()
        b = self.fields["body_b"][:count].long()
        b = torch.where(b >= 0, b, self.bodies + self.fields["shape_b"][:count])
        keys = ((a + 1) << 32) | (b + 1)
        sorted_keys, indices = keys.sort(stable=True)
        self.keys[:count].copy_(sorted_keys)
        self.indices[:count].copy_(indices)
        self.keys[count:].fill_(torch.iinfo(torch.int64).max)
        self.indices[count:] = torch.arange(count, self.capacity, device=world.device)
