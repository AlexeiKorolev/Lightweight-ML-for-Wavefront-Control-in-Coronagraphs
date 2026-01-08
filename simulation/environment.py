"""
CoronagraphEnvironment: A simulation environment for coronagraphic wavefront control.
This class sets up a coronagraphic imaging system with deformable mirrors (DMs),
wavefront sensors (WFS), and various optical components. It provides methods to manipulate the DM actuators,
capture images, compute contrast metrics, and generate diversity images for wavefront sensing.

This environment was designed to be compatible with reinforcement learning (RL) frameworks,
and training RL models on this environment can be a good extension of this work.
"""


from gymnasium import spaces
import gymnasium as gym
import numpy as np
from hcipy import *
import hcipy
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

class CoronagraphEnvironment(gym.Env):
    def __init__(self, telescope_diameter = 8., oversizing_factor = 16/15, 
                 wavelength_sci = 2.2e-6, num_modes = 25, zero_magnitude_flux = 3.9e10, #3.9e10 photon/s for a mag 0 star
                stellar_magnitude = 5, delta_t = 1e-3, pixels = 64, # sec, so a loop speed of 1kHz.
                num_iterations = 10, coronagraph_charge=4, num_airy=7, pixels_per_spacial_res=4,
                num_noise_modes=500,
                # Diversity / observation configuration
                diversity_enabled: bool = True,
                nudge_magnitude: float = 3e-7,
                nudge_mode_indices: list | None = None,
                num_diversity_pairs: int = 1,
                obs_noise_enabled: bool = False,
                obs_noise_level: float = 0.1,
                obs_delta_t: float | None = None,
                include_slopes: bool = True,
                # RL stability knobs
                action_scale: float = 1e-8,
                dm_clip: float | None = None,
                lyot_fraction: float = 0.8,
                mode_range: slice | np.ndarray | None = None,
                # Basis typet
                basis: str = 'harmonic'
                ):
        super().__init__()

        print(f"initializing coronagraph env. might take a minute.")

        self.telescope_diameter = telescope_diameter
        self.oversizing_factor = oversizing_factor
        self.pixels = pixels
        self.num_airy = num_airy
        self.pixels_per_spacial_res = pixels_per_spacial_res
        self.coronagraph_charge = coronagraph_charge
        self.num_iterations = num_iterations
        self.delta_t = delta_t 
        self.stellar_magnitude = stellar_magnitude
        self.num_modes = num_modes
        self.num_noise_modes = num_noise_modes

        self.mode_range = mode_range if mode_range is not None else slice(0, self.num_modes)

        self.wavelength_sci = wavelength_sci
        # Observation config
        self.diversity_enabled = diversity_enabled
        self.nudge_magnitude = float(nudge_magnitude)
        self.nudge_mode_indices = list(nudge_mode_indices) if nudge_mode_indices is not None else ([0] if basis.lower() == 'harmonic' else [3])
        self.num_diversity_pairs = int(num_diversity_pairs)
        self.obs_noise_level = float(obs_noise_level)
        self.obs_noise_enabled = bool(obs_noise_enabled)
        self.include_slopes = bool(include_slopes)
        self.obs_delta_t = delta_t if obs_delta_t is None else obs_delta_t
        # RL stability knobs
        self.action_scale = float(action_scale)
        self.dm_clip = float(dm_clip) if dm_clip is not None else None

        self.num_pupil_pixels = pixels * oversizing_factor
        self.pupil_grid_diameter = telescope_diameter * oversizing_factor
        self.pupil_grid = make_pupil_grid(self.num_pupil_pixels, self.pupil_grid_diameter)

        spatial_resolution = wavelength_sci / telescope_diameter
        self.focal_grid = make_focal_grid(q=pixels_per_spacial_res, num_airy=num_airy, spatial_resolution=spatial_resolution)

        VLT_aperture_generator = hcipy.aperture.make_circular_aperture(telescope_diameter)
        self.VLT_aperture = evaluate_supersampled(VLT_aperture_generator, self.pupil_grid, 4)

        self.wf = Wavefront(self.VLT_aperture, wavelength_sci)
        self.zero_magnitude_flux = zero_magnitude_flux
        self.wf.total_power = self.zero_magnitude_flux * 10**(-stellar_magnitude / 2.5)

        self.prop = FraunhoferPropagator(self.pupil_grid, self.focal_grid)

        self.unaberrated_PSF = self.prop.forward(self.wf)

        self.camera = NoiselessDetector(self.focal_grid)

        self.basis = basis.lower()
        if self.basis == 'zernike':
            # Number of Zernike modes
            self.dm_modes = make_zernike_basis(num_modes=self.num_modes, D=self.telescope_diameter, grid=self.pupil_grid, starting_mode=1, ansi=False, radial_cutoff=True, use_cache=True)
            self.dm_noise_modes = make_zernike_basis(num_modes=num_noise_modes, D=self.telescope_diameter, grid=self.pupil_grid, starting_mode=1, ansi=False, radial_cutoff=True, use_cache=True)
            # Normalizing each mode with the peak-to-peak value (max - min)
            self.dm_modes = ModeBasis([mode / np.ptp(mode) for mode in self.dm_modes], self.pupil_grid)
            self.dm_noise_modes = ModeBasis([mode / np.ptp(mode) for mode in self.dm_noise_modes], self.pupil_grid)
        elif self.basis == 'orthogonal':
            # Number of orthogonal modes
            zernike_basis = make_zernike_basis(num_modes=self.num_modes, D=self.telescope_diameter, grid=self.pupil_grid, starting_mode=1, ansi=False, radial_cutoff=True, use_cache=True)
            zernike_basis_noise = make_zernike_basis(num_modes=self.num_noise_modes, D=self.telescope_diameter, grid=self.pupil_grid, starting_mode=1, ansi=False, radial_cutoff=True, use_cache=True)

            def orthagonalize(surfaces):
                orthogonal_surfaces = []
                for i in range(surfaces.shape[0]):
                    v = surfaces[i].flatten()
                    for j in range(i):
                        u = orthogonal_surfaces[j]
                        coef = np.dot(v, u) / np.dot(u, u)
                        proj = coef * u
                        v = v - proj
                    orthogonal_surfaces.append(v)

                orthogonal_surfaces = np.array(orthogonal_surfaces)
                return orthogonal_surfaces 
            
            orthogonal_surfaces = orthagonalize(np.array(zernike_basis))
            orthogonal_surfaces_noise = orthagonalize(np.array(zernike_basis_noise))
            self.dm_modes = ModeBasis(Field(orthogonal_surfaces.T, grid=self.pupil_grid))
            self.dm_noise_modes = ModeBasis(Field(orthogonal_surfaces_noise.T, grid=self.pupil_grid))
        else:
            # Number of harmonic modes
            self.dm_modes = make_disk_harmonic_basis(self.pupil_grid, num_modes, telescope_diameter, 'neumann')
            self.dm_noise_modes = make_disk_harmonic_basis(self.pupil_grid, num_noise_modes, telescope_diameter, 'neumann')
            # Normalizing each mode with the peak-to-peak value (max - min)
            self.dm_modes = ModeBasis([mode / np.ptp(mode) for mode in self.dm_modes], self.pupil_grid)
            self.dm_noise_modes = ModeBasis([mode / np.ptp(mode) for mode in self.dm_noise_modes], self.pupil_grid)

        self.deformable_mirror = DeformableMirror(self.dm_modes)
        self.noise_gen_mirror = DeformableMirror(self.dm_noise_modes)

        self.lyot_mask = evaluate_supersampled(circular_aperture(telescope_diameter * lyot_fraction), self.pupil_grid, 4) # keep at point 8 for now, removes noise, test .7
        self.coro = VortexCoronagraph(self.pupil_grid, coronagraph_charge)
        self.lyot_stop = Apodizer(self.lyot_mask)

        self.f_number = 50
        self.num_lenslets = 40 # 40 lenslets along one diameter
        self.sh_diameter = 5e-3 # m

        # Zooms in on the microlens array
        self.magnification = self.sh_diameter / self.telescope_diameter
        self.magnifier = Magnifier(self.magnification)

        self.shwfs = SquareShackHartmannWavefrontSensorOptics(self.pupil_grid.scaled(self.magnification), self.f_number, \
                                                 self.num_lenslets, self.sh_diameter)
        self.shwfse = ShackHartmannWavefrontSensorEstimator(self.shwfs.mla_grid, self.shwfs.micro_lens_array.mla_index)
        self.max_value = 1

        self.slopes_shape = self.get_slopes().shape
        base_h, base_w = self.get_camera_image().shape
        # Determine number of channels for observation image stack
        self.channels = 1
        if self.diversity_enabled:
            # Baseline + (±nudge) per diversity pair
            self.channels = 1 + 2 * max(1, self.num_diversity_pairs)
        self.camera_shape = [self.channels, base_h, base_w]
        self.iteration_counter = num_iterations

        self.max_value = np.max(self.prop(self.wf).intensity)

        # print(self.max_value)

        # Use array low/high to match shapes explicitly. Allow wide ranges for robustness.
        image_low = np.zeros(self.camera_shape, dtype=np.float32)
        image_high = np.full(self.camera_shape, np.inf, dtype=np.float32)  # bright spikes allowed
        if self.include_slopes:
            slopes_low = np.full(self.slopes_shape, -np.inf, dtype=np.float32)
            slopes_high = np.full(self.slopes_shape, np.inf, dtype=np.float32)
        strehl_low = np.array([0.0], dtype=np.float32)
        strehl_high = np.array([np.inf], dtype=np.float32)  # contrast proxy may exceed 1

        # Build default nudge vectors (one per requested mode index), repeated per diversity pair if needed
        self.nudge_vectors = []
        for _ in range(max(1, self.num_diversity_pairs)):
            for idx in self.nudge_mode_indices:
                v = np.zeros(self.num_modes, dtype=np.float64)
                if 0 <= idx < self.num_modes:
                    v[idx] = self.nudge_magnitude
                self.nudge_vectors.append(v)

        obs_spaces = {
            "image": spaces.Box(low=image_low, high=image_high, shape=self.camera_shape, dtype=np.float32),
            "contrast": spaces.Box(low=strehl_low, high=strehl_high, shape=(1,), dtype=np.float32)
        }
        if self.include_slopes:
            obs_spaces["slopes"] = spaces.Box(low=slopes_low, high=slopes_high, shape=self.slopes_shape, dtype=np.float32)
        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = spaces.Box(low=-1e1, high=1e1, shape=(num_modes,), dtype=np.float32)

        # self.reset()

    # -------------------------
    # Modularity helpers
    # -------------------------
    def set_nudge_vectors(self, vectors: list[np.ndarray] | np.ndarray):
        """Set one or multiple nudge vectors used to generate diversity images.

        vectors can be a list of 1D arrays (num_modes,) or a 2D array (k, num_modes).
        """
        if isinstance(vectors, np.ndarray):
            if vectors.ndim == 1:
                vectors = [vectors]
            elif vectors.ndim == 2:
                vectors = [vectors[i] for i in range(vectors.shape[0])]
            else:
                raise ValueError("nudge vectors must be 1D or 2D numpy arrays")
        out = []
        for v in vectors:
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            if v.shape[0] != self.num_modes:
                raise ValueError(f"nudge vector length {v.shape[0]} != num_modes {self.num_modes}")
            out.append(v)
        self.nudge_vectors = out

    def _sanitize_image(self, img: np.ndarray) -> np.ndarray:
        img = np.asarray(img, dtype=np.float32)
        return np.nan_to_num(img, posinf=np.finfo(np.float32).max, neginf=0.0)

    def _capture_image_with_dm(self, dm_act: np.ndarray, delta_t: float, coronagraph_enabled: bool, noise_enabled: bool) -> np.ndarray:
        original = self.deformable_mirror.actuators.copy()
        try:
            self.deformable_mirror.flatten()
            self.deformable_mirror.actuators = np.asarray(dm_act, dtype=np.float64)
            return self._sanitize_image(self.get_camera_image(delta_t=delta_t, coronagraph_enabled=coronagraph_enabled, crop=False, noise_enabled=noise_enabled))
        finally:
            self.deformable_mirror.flatten()
            self.deformable_mirror.actuators = original

    def generate_diversity_images(self, baseline_dm: np.ndarray | None = None, delta_t: float | None = None, noise_enabled: bool | None = None) -> np.ndarray:
        """Return stacked images (C, H, W): baseline plus ± nudges if enabled.

        - If diversity is disabled, returns a single-channel stack [baseline].
        - If enabled, returns [baseline, +v1, -v1, +v2, -v2, ...].
        """
        if baseline_dm is None:
            baseline_dm = self.deformable_mirror.actuators.copy()
        dt = self.obs_delta_t if delta_t is None else delta_t
        nz = self.obs_noise_enabled if noise_enabled is None else noise_enabled

        # Baseline
        baseline_img = self._capture_image_with_dm(baseline_dm, dt, coronagraph_enabled=True, noise_enabled=nz)

        stack = [baseline_img]

        if self.diversity_enabled and self.nudge_vectors:
            for v in self.nudge_vectors:
                plus = self._capture_image_with_dm(baseline_dm + v, dt, True, nz)
                minus = self._capture_image_with_dm(baseline_dm - v, dt, True, nz)
                stack.extend([plus, minus])

        return np.stack(stack, axis=0).astype(np.float32)

    def set_random_noise_dm(self, noise=1e-7, num_modes: int | None = None):
        # Put actuators at random values, putting a little more power in low-order modes
        noise = np.abs(noise)
        
        self.noise_gen_mirror.flatten()

        action = np.random.randn(self.num_noise_modes)

        self.noise_gen_mirror.actuators = action

        if num_modes is not None and 0 < num_modes < self.num_noise_modes:
            relevant_values = action[:num_modes]
            action = np.zeros_like(action)
            action[:num_modes] = relevant_values

        action *= noise * self.wavelength_sci / np.std(self.noise_gen_mirror.surface)

        magnitude = np.linalg.norm(action)

        action /= magnitude
        action *= noise

        if self.basis == 'zernike':
            action *= np.sqrt(5.0, dtype=np.float16) # scaling zernike so that it is similar to harmonic noise levels.
        
        elif self.basis == 'orthogonal':
            action /= np.sqrt(5.0, dtype=np.float16) # scaling orthogonal so that it is similar to harmonic noise levels.


        self.noise_gen_mirror.actuators = action


    def set_random_dm(self, noise=1e-7):
        # Put actuators at random values, putting a little more power in low-order modes
        noise = np.abs(noise)

        self.deformable_mirror.flatten()

        action = np.random.randn(self.num_modes)  / (np.arange(self.num_modes) + 10)

        # cropping action to only use certain modes
        relevant_values = action[self.mode_range]
        action = np.zeros_like(action)
        action[self.mode_range] = relevant_values

        self.deformable_mirror.actuators = action

        action *= noise * self.wavelength_sci / np.std(self.deformable_mirror.surface)

        magnitude = np.linalg.norm(action)

        action /= magnitude
        action *= noise

        if self.basis == 'zernike':
            action *= np.sqrt(5.0, dtype=np.float16) # scaling zernike so that it is similar to harmonic noise levels.

        elif self.basis == 'orthogonal':
            action /= np.sqrt(5.0, dtype=np.float16) # scaling orthogonal so that it is similar to harmonic noise levels.


        self.deformable_mirror.actuators = action
    
    def generate_uncorrected_dm(self, dm_mag=1e-7, noise_mag=1e-7):
        self.set_random_dm(noise=dm_mag)
        self.set_random_noise_dm(noise=noise_mag)
        noise_actuators = np.array(self.noise_gen_mirror.actuators.copy())
        noise_actuators[:self.num_modes] = 0.0

        noise_actuators = noise_actuators / (np.linalg.norm(noise_actuators)) * noise_mag

        self.noise_gen_mirror.actuators = noise_actuators

    def set_dm(self, action):
        # Directly set the DM actuators
        self.deformable_mirror.actuators = np.asarray(action, dtype=np.float64)
        if self.dm_clip is not None:
            self.deformable_mirror.actuators = np.clip(self.deformable_mirror.actuators, -self.dm_clip, self.dm_clip)

    def set_relevant_dm(self, action):
        self.deformable_mirror.flatten()
        # Directly set only the relevant DM actuators (preserve previous state)
        current_actuators = np.asarray(self.deformable_mirror.actuators, dtype=np.float64)
        current_actuators[self.mode_range] = np.asarray(action, dtype=np.float64)
        self.deformable_mirror.actuators = current_actuators
        if self.dm_clip is not None:
            self.deformable_mirror.actuators = np.clip(self.deformable_mirror.actuators, -self.dm_clip, self.dm_clip)

    def add_dm(self, action):
        # Additive update relative to current actuators (preserve previous state)
        self.deformable_mirror.actuators = np.asarray(self.deformable_mirror.actuators, dtype=np.float64) + np.asarray(action, dtype=np.float64)
        if self.dm_clip is not None:
            self.deformable_mirror.actuators = np.clip(self.deformable_mirror.actuators, -self.dm_clip, self.dm_clip)

    def get_relevant_dm_actuators(self):
        return self.deformable_mirror.actuators[self.mode_range]

    def get_slopes(self):
        wfs_wf = self.shwfs(self.magnifier(self.deformable_mirror(self.wf)))
        # Produces an image as if the camera was exposed to the light for this amount of time.
        self.camera.integrate(wfs_wf, 1)
        image = self.camera.read_out()

        slopes = self.shwfse.estimate([image])
        return slopes


    def get_perfect_adjustment(self):
        return self.deformable_mirror.actuators * -1
    
    def get_camera_image(self, delta_t=1e3, crop=False, crop_width=40, coronagraph_enabled=True, noise_enabled=False):
        def crop_image(img, width=40):
            if len(img.shape) == 1:
                img = img.reshape(int(np.sqrt(img.shape[0])), int(np.sqrt(img.shape[0])))

            center = (img.shape[0] // 2, img.shape[1] // 2)
            half_width = width // 2
            return img[center[0] - half_width: center[0] + half_width, center[1] - half_width: center[1] + half_width]

        # Read out WFS camera

        if coronagraph_enabled:
            propagrated_wf = self.prop(self.lyot_stop(self.coro(self.deformable_mirror(self.noise_gen_mirror(self.wf)))))
        else: 
            propagrated_wf = self.prop(self.lyot_stop(self.deformable_mirror(self.noise_gen_mirror(self.wf))))

        self.camera.integrate(propagrated_wf, delta_t)
        wfs_image = self.camera.read_out()
        if noise_enabled: 
            wfs_image_noisy = large_poisson(wfs_image).astype('float')
            wfs_image = self.obs_noise_level * wfs_image_noisy + (1 - self.obs_noise_level) * wfs_image
        wfs_image = wfs_image.reshape(int(np.sqrt(wfs_image.size)), int(np.sqrt(wfs_image.size)))

        return crop_image(wfs_image, width=crop_width) if crop else wfs_image


    def lod_to_pixels(self, lod: float) -> float:
        """Convert a separation in units of λ/D to pixels on the detector image.

        With the focal grid created via make_focal_grid(q=pixels_per_spacial_res, ...),
        the pixel scale is q pixels per λ/D. Hence: pixels = lod * q.
        """
        return float(lod) * float(self.pixels_per_spacial_res)

    def pixels_to_lod(self, pixels: float) -> float:
        """Convert pixels on the detector image to units of λ/D."""
        return float(pixels) / float(self.pixels_per_spacial_res)

    def get_contrast(self, corona_image=None, clear_image=None, delta_t=None, *, inner_lod: float | None = None, outer_lod: float | None = None, half: str = "right"):
        # Generate images if not provided; use noiseless frames for a stable metric
        if corona_image is None:
            if delta_t is not None:
                corona_image = self.get_camera_image(delta_t, coronagraph_enabled=True, crop=False, noise_enabled=False)
            else:
                corona_image = self.get_camera_image(coronagraph_enabled=True, crop=False, noise_enabled=False)

        if clear_image is None:
            if delta_t is not None:
                clear_image = self.get_camera_image(delta_t, coronagraph_enabled=False, crop=False, noise_enabled=False)
            else:
                clear_image = self.get_camera_image(coronagraph_enabled=False, crop=False, noise_enabled=False)

        # Ensure numpy arrays and same shape
        corona_image = np.asarray(corona_image)
        clear_image = np.asarray(clear_image)
        assert corona_image.shape == clear_image.shape, "get_contrast images different shapes."

        img_height, img_width = corona_image.shape

        def create_circular_mask(h, w, center=None, radius=None):
            if center is None:
                center = (int(w / 2), int(h / 2))
            if radius is None:
                radius = min(center[0], center[1], w - center[0], h - center[1])
            Y, X = np.ogrid[:h, :w]
            dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
            return dist_from_center <= radius  # boolean mask

        # D-shaped region (half-annulus): outer minus inner, restricted to chosen half-plane
        # Radii can be provided in λ/D; otherwise fallback to pixel radii 18 and 35
        if inner_lod is not None:
            r_in = int(round(self.lod_to_pixels(inner_lod)))
        else:
            r_in = 3
        if outer_lod is not None:
            r_out = int(round(self.lod_to_pixels(outer_lod)))
        else:
            r_out = 10
        inner_circle = create_circular_mask(img_height, img_width, radius=r_in)
        outer_circle = create_circular_mask(img_height, img_width, radius=r_out)
        half_plane = np.zeros((img_height, img_width), dtype=bool)
        if half.lower() == "left":
            half_plane[:, : img_width // 2] = True
        else:
            half_plane[:, img_width // 2 :] = True  # right half (default)
        annulus = np.logical_and(outer_circle, np.logical_not(inner_circle))

        # Keep the mask as a ring, becuse my problem is defined in a fully correctable way.
        mask = annulus # np.logical_and(half_plane, annulus)  # boolean mask

        # Contrast definition: mean coronagraph intensity in mask over PEAK of aberrated non-coronagraph image
        num = float(np.mean(corona_image[mask]))
        denom = float(np.max(clear_image))  # use global peak, not masked
        denom = max(denom, 1e-20)

        return num / denom

    def get_strehl_ratio(self):
        # max_aberrated_value = get_camera_image(self, delta_t=1e3, coronagraph_enabled=False, crop=False, noise_enabled=False).max()
        wf_aberrated = self.deformable_mirror(self.wf)
        psf_aberrated = self.prop(wf_aberrated).intensity
        peak_aberrated = np.max(psf_aberrated)

        # print(f"psf_aberrated.shape: {psf_aberrated.shape}")
        # print(f"pupil grid shape: {self.pupil_grid.shape}")
        # print(f"VLT_aperture shape: {self.VLT_aperture.shape}")
        # print(f"wavefront shape: {self.wf.grid.shape}")
        # print(f"aberrated wavefront shape: {wf_aberrated.grid.shape}")
        # print(f"propagated wavefront shape: {self.prop(wf_aberrated).grid.shape}")
        # print(f"focal grid shape: {self.focal_grid.shape}")
        # psf_ideal = self.prop(self.wf).intensity
        # peak_ideal = np.max(psf_ideal)

        strehl = peak_aberrated / self.max_value

        return strehl

    def _get_obs(self):
        # Images stack (C,H,W)
        images = self.generate_diversity_images()
        # Slopes and strehl
        if self.include_slopes:
            slopes = np.asarray(self.get_slopes(), dtype=np.float32)
            slopes = np.nan_to_num(slopes, posinf=0.0, neginf=0.0)
        contrast = np.array([self.get_contrast(delta_t=1e15)], dtype=np.float32)
        contrast = np.nan_to_num(contrast, posinf=np.finfo(np.float32).max, neginf=0.0)

        observation = {
            "image": images,
            "contrast": contrast
        }
        if self.include_slopes:
            observation["slopes"] = slopes
    
        # Robustness: avoid hard crash; warn if out of bounds
        if not self.observation_space.contains(observation):
            # Optionally clip images to observation space high if finite
            img_space = self.observation_space.spaces["image"]
            finite_high = np.isfinite(img_space.high)
            if np.any(finite_high):
                observation["image"] = np.minimum(observation["image"], img_space.high)
        return observation


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Reset the environment to a starting state
        self.deformable_mirror.flatten()
        if options is not None and "noise" in options:
            self.set_random_dm(noise=options["noise"])
        else:
            self.set_random_dm()

        observation = self._get_obs()
        # Reset iteration counter.

        """self.current_state = ... # Define your initial state
        observation = self.current_state # or transform the state into an observation"""

        info = {}
        return observation, info

    def _compute_reward(self):
        # Use high-exposure contrast as a proxy; ensure numerical stability
        contrast = self.get_contrast(delta_t=1e15)        
        # Guard against NaN/Inf and non-positive values
        c = float(np.nan_to_num(contrast, nan=1e-20, posinf=1e-20, neginf=1e-20))
        c = max(c, 1e-20)
        return 1 / c # -np.log10(c)  # higher is better

    def step(self, action):
        # Update the environment state based on the action
        assert action.shape == self.deformable_mirror.actuators.shape

        # Scale down the action to keep DM updates numerically safe
        self.set_dm(action=action * self.action_scale)
        self.iteration_counter -= 1

        reward = self._compute_reward()

        terminated = self.iteration_counter <= 0
        truncated = False

        info = {}

        observation = self._get_obs()
        
        return observation, reward, terminated, truncated, info

    def render(self, mode="human"):
        # Implement visualization if needed
        ...

    def close(self):
        # Implement cleanup if needed
        ...


if __name__ == "__main__":
    env = CoronagraphEnvironment()
    img = env.get_camera_image(delta_t=1e-3, coronagraph_enabled=False, crop=False)
    plt.imshow(img, cmap='inferno')
    plt.colorbar()
    plt.title("Camera Image without Coronagraph")
    plt.show()

    img = env.get_camera_image(delta_t=1e-3, coronagraph_enabled=True, crop=False)
    plt.imshow(img, cmap='inferno')
    plt.colorbar()
    plt.title("Camera Image with Coronagraph")
    plt.show()