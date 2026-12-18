//! Layered view cache for Materials Laboratory plots.
use super::plots::PlotTheme;
pub(super) use super::raster::{rasterize_diffraction, rasterize_map};
use super::viewport::{Viewport2D, ViewportCacheKey};
use super::{Observation, Paint};
use crate::ui::themes::pal;
use egui::{Color32, ColorImage, Context, Rect, TextureHandle, TextureOptions};
use hive_analytics::{local::LocalMap, scattering::ReciprocalPlane};

mod data;

#[cfg(test)]
pub(super) use data::top_three_peaks;
use data::{build_diffraction_data, build_map_geometry, build_map_paint};
pub(super) use data::{DiffractionDataCache, MapGeometryCache, MapPaintCache};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ObsKey {
    version: u64,
    obs_ptr: usize,
    show_example: bool,
    case: usize,
}

impl ObsKey {
    pub fn new(version: u64, obs: &Observation, show_example: bool, case: usize) -> Self {
        Self {
            version,
            obs_ptr: obs as *const Observation as usize,
            show_example,
            case,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapGeometryKey {
    obs: ObsKey,
    axes: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapPaintKey {
    obs: ObsKey,
    mode: Paint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapTextureKey {
    obs: ObsKey,
    axes: [usize; 2],
    mode: Paint,
    pixel_size: [usize; 2],
    ppp_bits: u32,
    viewport: ViewportCacheKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiffractionTextureKey {
    obs: ObsKey,
    pixel_size: [usize; 2],
    ppp_bits: u32,
    viewport: ViewportCacheKey,
}

pub(super) struct MapCacheRequest<'a> {
    pub obs_key: ObsKey,
    pub map: &'a LocalMap,
    pub axes: [usize; 2],
    pub colors: &'a [Color32],
    pub mode: Paint,
    pub outer_rect: Rect,
    pub viewport: Viewport2D,
}

struct CacheSlot<K, V>(Option<(K, V)>);

impl<K, V> Default for CacheSlot<K, V> {
    fn default() -> Self {
        Self(None)
    }
}

impl<K: PartialEq, V> CacheSlot<K, V> {
    fn invalidate(&mut self) {
        self.0 = None;
    }

    fn ensure(&mut self, key: K, build: impl FnOnce() -> V) -> (&V, bool) {
        let hit = matches!(&self.0, Some((cached_key, _)) if *cached_key == key);
        if !hit {
            self.0 = None;
        }
        let (_, value) = self.0.get_or_insert_with(|| (key, build()));
        (value, !hit)
    }
}

struct TextureSlot<K> {
    key: Option<K>,
    handle: Option<TextureHandle>,
}

impl<K> Default for TextureSlot<K> {
    fn default() -> Self {
        Self {
            key: None,
            handle: None,
        }
    }
}

impl<K: PartialEq> TextureSlot<K> {
    /// Clears only the cache key so the existing GPU texture handle can be updated in place.
    fn invalidate(&mut self) {
        self.key = None;
    }

    fn ensure(
        &mut self,
        ctx: &Context,
        name: &str,
        key: K,
        rasterize: impl FnOnce() -> ColorImage,
    ) -> (&TextureHandle, bool) {
        let key_matches = self.key.as_ref() == Some(&key);
        let mut rebuilt = false;
        let handle = match &mut self.handle {
            Some(handle) => {
                if !key_matches {
                    handle.set(rasterize(), TextureOptions::LINEAR);
                    self.key = Some(key);
                    rebuilt = true;
                }
                handle
            }
            slot @ None => {
                self.key = Some(key);
                rebuilt = true;
                slot.insert(ctx.load_texture(name, rasterize(), TextureOptions::LINEAR))
            }
        };
        (handle, rebuilt)
    }
}

#[derive(Default)]
pub(super) struct ViewCache {
    theme: Option<PlotTheme>,
    map_geom: CacheSlot<MapGeometryKey, MapGeometryCache>,
    map_paint: CacheSlot<MapPaintKey, MapPaintCache>,
    map_tex: TextureSlot<MapTextureKey>,
    diff_data: CacheSlot<ObsKey, DiffractionDataCache>,
    diff_tex: TextureSlot<DiffractionTextureKey>,

    #[cfg(test)]
    pub(super) stats: CacheStats,
}

#[cfg(test)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheStats {
    pub map_geometry_rebuilds: u64,
    pub map_paint_rebuilds: u64,
    pub map_texture_rebuilds: u64,
    pub diffraction_data_rebuilds: u64,
    pub diffraction_texture_rebuilds: u64,
}

fn pixel_dimensions(ctx: &Context, size_pt: egui::Vec2, ppp: f32) -> [usize; 2] {
    let max_side = ctx.input(|i| i.max_texture_side).clamp(1, 4096) as f32;
    let ppp = ppp.min(max_side / size_pt.x.max(size_pt.y).max(1.));
    [
        (size_pt.x * ppp).round().max(1.0) as usize,
        (size_pt.y * ppp).round().max(1.0) as usize,
    ]
}

impl ViewCache {
    /// Palette changes do not affect projection or bond geometry.
    fn refresh_theme(&mut self) {
        let theme = PlotTheme::from_palette(&pal());
        if self.theme != Some(theme) {
            self.theme = Some(theme);
            self.map_paint.invalidate();
            self.map_tex.invalidate();
            self.diff_data.invalidate();
            self.diff_tex.invalidate();
        }
    }

    pub(super) fn ensure_map(
        &mut self,
        ctx: &Context,
        req: MapCacheRequest<'_>,
    ) -> (&MapGeometryCache, &MapPaintCache, &TextureHandle) {
        self.refresh_theme();
        let geom_key = MapGeometryKey {
            obs: req.obs_key,
            axes: req.axes,
        };
        let (geom, geom_rebuilt) = self
            .map_geom
            .ensure(geom_key, || build_map_geometry(req.map, req.axes));

        let paint_key = MapPaintKey {
            obs: req.obs_key,
            mode: req.mode,
        };
        let (paint, paint_rebuilt) = self
            .map_paint
            .ensure(paint_key, || build_map_paint(req.map, req.colors, req.mode));

        let ppp = ctx.pixels_per_point();
        let pixel_size = pixel_dimensions(ctx, req.outer_rect.size(), ppp);
        let tex_key = MapTextureKey {
            obs: req.obs_key,
            axes: req.axes,
            mode: req.mode,
            pixel_size,
            ppp_bits: ppp.to_bits(),
            viewport: req.viewport.cache_key(),
        };

        let (tex, tex_rebuilt) = self.map_tex.ensure(ctx, "lab-map-plot", tex_key, || {
            rasterize_map(geom, paint, req.outer_rect, pixel_size, ppp, req.viewport)
        });

        #[cfg(test)]
        {
            self.stats.map_geometry_rebuilds += u64::from(geom_rebuilt);
            self.stats.map_paint_rebuilds += u64::from(paint_rebuilt);
            self.stats.map_texture_rebuilds += u64::from(tex_rebuilt);
        }
        #[cfg(not(test))]
        let _ = (geom_rebuilt, paint_rebuilt, tex_rebuilt);

        (geom, paint, tex)
    }

    pub(super) fn ensure_diffraction_data(
        &mut self,
        obs_key: ObsKey,
        section: &ReciprocalPlane,
    ) -> &DiffractionDataCache {
        self.refresh_theme();
        let (data, rebuilt) = self
            .diff_data
            .ensure(obs_key, || build_diffraction_data(section));
        #[cfg(test)]
        {
            self.stats.diffraction_data_rebuilds += u64::from(rebuilt);
        }
        #[cfg(not(test))]
        let _ = rebuilt;
        data
    }

    pub(super) fn ensure_diffraction(
        &mut self,
        ctx: &Context,
        obs_key: ObsKey,
        section: &ReciprocalPlane,
        outer_rect: Rect,
        viewport: Viewport2D,
    ) -> (&DiffractionDataCache, &TextureHandle) {
        self.refresh_theme();
        let (data, data_rebuilt) = self
            .diff_data
            .ensure(obs_key, || build_diffraction_data(section));

        let ppp = ctx.pixels_per_point();
        let pixel_size = pixel_dimensions(ctx, outer_rect.size(), ppp);
        let tex_key = DiffractionTextureKey {
            obs: obs_key,
            pixel_size,
            ppp_bits: ppp.to_bits(),
            viewport: viewport.cache_key(),
        };

        let (tex, tex_rebuilt) = self
            .diff_tex
            .ensure(ctx, "lab-diffraction-plot", tex_key, || {
                rasterize_diffraction(data, section, outer_rect, pixel_size, ppp, viewport)
            });

        #[cfg(test)]
        {
            self.stats.diffraction_data_rebuilds += u64::from(data_rebuilt);
            self.stats.diffraction_texture_rebuilds += u64::from(tex_rebuilt);
        }
        #[cfg(not(test))]
        let _ = (data_rebuilt, tex_rebuilt);

        (data, tex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::study::Plan;
    use crate::ui::themes::set_pal;
    use egui::{vec2, Pos2};
    use hive_core::{find_preset, parse_yaml_config, CpuSimulation};

    #[test]
    fn refresh_theme_invalidates_paint_and_textures_while_reusing_handles() {
        let saved_pal = pal();
        let mut alt_pal = saved_pal;
        alt_pal.dark = !saved_pal.dark;
        alt_pal.emerald = Color32::from_rgb(12, 200, 140);

        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut plan = Plan::new(&cfg);
        plan.order = 8;
        let sim = CpuSimulation::try_new(&cfg, 17).unwrap();
        let snap = sim.snapshot();
        let obs = Observation::from_snapshot(&snap, Some(&snap), &plan).unwrap();
        let plane = obs.plane.as_ref().unwrap();
        let ctx = Context::default();
        let key = ObsKey::new(1, &obs, false, 0);
        let colors = [Color32::from_rgb(200, 100, 50)];
        let outer = Rect::from_min_size(Pos2::ZERO, vec2(320.0, 240.0));
        let vp = Viewport2D::default();

        let mut cache = ViewCache::default();
        let map_id_before = cache
            .ensure_map(
                &ctx,
                MapCacheRequest {
                    obs_key: key,
                    map: &obs.map,
                    axes: [0, 1],
                    colors: &colors,
                    mode: Paint::Species,
                    outer_rect: outer,
                    viewport: vp,
                },
            )
            .2
            .id();
        let diff_id_before = cache.ensure_diffraction(&ctx, key, plane, outer, vp).1.id();

        assert_eq!(
            cache.stats,
            CacheStats {
                map_geometry_rebuilds: 1,
                map_paint_rebuilds: 1,
                map_texture_rebuilds: 1,
                diffraction_data_rebuilds: 1,
                diffraction_texture_rebuilds: 1,
            }
        );

        set_pal(alt_pal);
        let map_id_after = cache
            .ensure_map(
                &ctx,
                MapCacheRequest {
                    obs_key: key,
                    map: &obs.map,
                    axes: [0, 1],
                    colors: &colors,
                    mode: Paint::Species,
                    outer_rect: outer,
                    viewport: vp,
                },
            )
            .2
            .id();
        let diff_id_after = cache.ensure_diffraction(&ctx, key, plane, outer, vp).1.id();
        set_pal(saved_pal);

        assert_eq!(map_id_before, map_id_after);
        assert_eq!(diff_id_before, diff_id_after);
        assert_eq!(
            cache.stats,
            CacheStats {
                map_geometry_rebuilds: 1,
                map_paint_rebuilds: 2,
                map_texture_rebuilds: 2,
                diffraction_data_rebuilds: 2,
                diffraction_texture_rebuilds: 2,
            }
        );
    }
}
