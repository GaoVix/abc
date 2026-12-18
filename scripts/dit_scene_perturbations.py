"""Rendered dishrack adaptations of Figure 4's seven intervention axes.

No training data or calibrated sidecar is changed. Geometry is read from the
actual rendered evaluation world, using the checkpoint's own reference mean.
"""
from __future__ import annotations

import copy
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from abc_minimal.cape import mujoco_camera_geometry
from scripts.libero_plus_corruptions import corrupt

CONDITIONS = ("clean", "repeat", "camera", "layout", "robot_init", "background", "lighting", "language", "sensor")
PARAMETERS = {
    "camera": {"top_local_y_rotation_degrees": 10., "reference": "LIBERO-Plus C3 published 2..10 degrees"},
    "layout": {"plate_world_xy_translation_norm_m": .05, "selection": "first collision-free direction among +y,-y,+x,-x", "reference": "O2 target displacement; 5cm adapted to dishrack, no exact LIBERO strength claim"},
    "robot_init": {"left_joint1_delta_rad": .1, "right_joint1_delta_rad": -.1, "reference": "published initial-joint perturbation magnitudes 0.1..0.5"},
    "background": {"material": "existing groundplane checker", "surfaces": "floor, walls, tabletop", "foreground_protection": "restore clean robot/task RGB using MuJoCo segmentation", "reference": "B2 adapted surface appearance; rendered procedural checker with segmentation composite, not LIBERO textures"},
    "lighting": {"diffuse_rgb": [.7, .2, .2], "direction": [.5, .5, -1.], "reference": "L1 color / L2 direction; adapted values, not Figure4 exact light"},
    "language": {"prompt": "sim place the flat dishes used for serving meals into the drying rack", "reference": "R2 common-sense rewrite of same goal"},
    "sensor": {"family": "gaussian", "severity": 5, "sigma_pixels": 5, "cameras": ["top"], "reference": "official sensor family and severity"},
}


class Scene:
    def __init__(self, seed, prompt):
        import abc_sim
        self.env = abc_sim.make_env(task="dishrack", prompt=prompt, render_cameras=True,
                                   camera_backend="mujoco", camera_height=168, camera_width=224)
        self.env.reset(seed=seed, options={"randomization": {
            "plate_count": 3, "plate_variant": "plate_0", "dish_rack_variant": "dish_rack_0",
            "randomize_variants": False, "randomize_scales": False,
            "randomize_arm_bases": False, "arm_base_source": "xml"}})
        self.seed, self.prompt = seed, prompt
        self.model, self.data = self.env.model, self.env.data
        self.original_qpos = self.data.qpos.copy()
        self.original_qvel = self.data.qvel.copy()
        self.original_minimum_contact = min((float(c.dist) for c in self.data.contact), default=0.)
        self.saved = {key: getattr(self.model, key).copy() for key in
                      ("cam_quat", "cam_pos", "cam_fovy", "geom_matid", "geom_rgba", "mat_rgba", "light_diffuse", "light_dir")}
        self.background_geoms = []
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name or ""
            body = self.model.body(int(self.model.geom_bodyid[i])).name or ""
            if name in ("floor", "back_wall", "left_wall", "right_wall") or body == "play_table":
                if self.model.geom_rgba[i, 3] > .5 and self.model.geom_group[i] != 3:
                    self.background_geoms.append(i)
        if not self.background_geoms:
            raise ValueError("no actual background surfaces found")
        self.geom_classes = self._geom_classes()
        self.clean_images = {c: x.copy() for c, x in self.env.get_obs()["images"].items()}

    def _geom_classes(self):
        result = np.zeros(self.model.ngeom, dtype=np.int32)
        for i, body_id in enumerate(self.model.geom_bodyid):
            body = int(body_id)
            while body:
                name = self.model.body(body).name or ""
                if name in ("left_arm", "right_arm"):
                    result[i] = 1
                    break
                if name == "dishrack" or name == "plate" or name.startswith("plate_"):
                    result[i] = 2
                    break
                body = int(self.model.body_parentid[body])
        return result

    def restore(self):
        for key, value in self.saved.items():
            getattr(self.model, key)[:] = value
        self.data.qpos[:] = self.original_qpos
        self.data.qvel[:] = self.original_qvel
        mujoco.mj_forward(self.model, self.data)

    def observation(self, condition):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.restore()
        m, d = self.model, self.data
        actual_translation = None
        if condition == "camera":
            index = m.camera("top").id
            quaternion = m.cam_quat[index]
            rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]) * Rotation.from_rotvec([0, np.deg2rad(10), 0])
            m.cam_quat[index] = rotation.as_quat()[[3, 0, 1, 2]]
        elif condition == "layout":
            joints = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
                      and (m.joint(i).name or "").startswith("plate")]
            if not joints:
                raise ValueError("no actual plate free joints")
            for translation in ((0, .05), (0, -.05), (.05, 0), (-.05, 0)):
                d.qpos[:] = self.original_qpos
                for i in joints:
                    index = m.jnt_qposadr[i]
                    d.qpos[index:index+2] += translation
                mujoco.mj_forward(m, d)
                if min((float(c.dist) for c in d.contact), default=0.) >= self.original_minimum_contact - 1e-6:
                    actual_translation = list(translation)
                    break
            if actual_translation is None:
                raise ValueError("no collision-free 5cm plate displacement in this snapshot")
        elif condition == "robot_init":
            for side, delta in (("left", .1), ("right", -.1)):
                joint = m.joint(f"{side}_joint1").id
                index = m.jnt_qposadr[joint]
                d.qpos[index] += delta
                if m.jnt_limited[joint] and not m.jnt_range[joint, 0] <= d.qpos[index] <= m.jnt_range[joint, 1]:
                    raise ValueError("robot perturbation exceeds actual joint limit")
        elif condition == "background":
            material = m.material("groundplane").id
            m.geom_matid[self.background_geoms] = material
        elif condition == "lighting":
            m.light_diffuse[:] = [.7, .2, .2]
            m.light_dir[:] = [.5, .5, -1.]
        mujoco.mj_forward(m, d)
        raw = self.env.get_obs()
        observation = dict(state=np.asarray(raw["state"], np.float32).copy(),
                           images={c: x.copy() for c, x in raw["images"].items()},
                           prompt=PARAMETERS["language"]["prompt"] if condition == "language" else self.prompt)
        observation.update(mujoco_camera_geometry(m, d, ("top", "left", "right"), 168, 224))
        masks = {}
        renderer = self.env.renderer
        renderer.enable_segmentation_rendering()
        try:
            for camera in observation["images"]:
                renderer.update_scene(d, camera=camera)
                segmentation = renderer.render().copy()
                ids, types = segmentation[..., 0], segmentation[..., 1]
                valid = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0) & (ids < m.ngeom)
                classes = np.zeros(ids.shape, np.int32)
                classes[valid] = self.geom_classes[ids[valid]]
                masks[camera] = {"robot": classes == 1, "task": classes == 2, "background": classes == 0}
        finally:
            renderer.disable_segmentation_rendering()
        restored_values = {}
        if condition == "background":
            # Render real material changes, then protect task/robot pixels.
            # This isolates context despite antialiasing and specular spillover;
            # record the composite explicitly rather than call it a raw render.
            for camera, groups in masks.items():
                foreground = ~groups["background"]
                restored_values[camera] = int(np.count_nonzero((observation["images"][camera] != self.clean_images[camera])[:, foreground]))
                observation["images"][camera][:, foreground] = self.clean_images[camera][:, foreground]
        if condition == "sensor":
            # Use the official 224px policy-grid operation; preserve padding.
            from abc_minimal.preprocess import resize_pad_raw
            square = (resize_pad_raw(observation["images"]["top"]).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            pixels, _ = corrupt(square, "gaussian", 5, self.seed)
            # Keep raw grid for synchronized geometry; crop only inserted pad.
            observation["images"]["top"] = pixels[28:196].transpose(2, 0, 1).copy()
        details = dict(seed=self.seed, condition=condition, parameters=copy.deepcopy(PARAMETERS.get(condition, {})),
                       actual_state=observation["state"].tolist(), qpos=d.qpos.tolist(),
                       contacts=int(d.ncon), minimum_contact_distance=min((float(x.dist) for x in d.contact), default=0.),
                       background_geom_ids=self.background_geoms,
                       foreground_channel_values_restored=restored_values,
                       plate_translation_xy_m=actual_translation,
                       camera_to_world={c: p.tolist() for c, p in observation["camera_to_world"].items()},
                       camera_intrinsics={c: p.tolist() for c, p in observation["camera_intrinsics"].items()})
        return observation, masks, details

    def close(self):
        self.env.close()
