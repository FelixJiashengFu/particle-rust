# Third-Party Notices

The project [license](LICENSE) covers only the project's own work. The parts listed below keep their own licenses, which the project license neither replaces nor restricts.

## Particle HIVE

Particle/Dance began as a reworking of **Particle HIVE** (<https://github.com/0ffz/particle-hive>) by Danielle Voznyy. No Kotlin source file is included. The YAML scene format, several default settings, the constants of the soft wall and of the velocity-rescaling thermostat, the scalar constant force along y and parameters of the presets `05_tersoff_covalent.yml` and `10_benchmark_100k.yml` were taken over and expressed anew in Rust, WGSL and YAML.

```
MIT License

Copyright (c) 2025 Danielle Voznyy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Liquid Glass UI

The liquid glass shading of the studio interface
(`crates/hive-gpu/src/shaders/glass.wgsl`, `crates/hive-gpu/src/glass.rs`) is a WGSL port of the
lens shader in `src/components/liquid-glass/engine.ts` of **Liquid Glass UI**
(<https://github.com/bilalgursen/liquid-glass>, documentation at
<https://liquidglass.onemorethink.dev/docs>). Its spring constants and the light of a press are
used by `crates/hive-app/src/ui/glass/`.

```
MIT License

Copyright (c) 2026 Bilal Abdullah Gürşen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Yejian PDF

The names, colours and groups of 24 of the studio's themes (`crates/hive-app/src/ui/themes/`)
and the way the interface follows a light or dark background come from the reading backgrounds
of **Yejian PDF** (<https://github.com/FelixJiashengFu/Yejian-PDF>), MIT License,
Copyright (c) 2026 Yejian PDF Contributors. The patterns are redrawn as procedural shaders in
`crates/hive-gpu/src/shaders/background.wgsl`; no images are copied.

## LXGW WenKai

The executable embeds the unmodified Regular face of LXGW WenKai v1.530 by the LXGW WenKai and Klee project authors. Its license is the SIL Open Font License 1.1. The upstream copyright and license text are shipped as `LXGW-WenKai-OFL.txt` in release archives. The upstream TTF has SHA-256 `2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b`. [Font release](https://github.com/lxgw/LxgwWenKai/releases/tag/v1.530) · [Bundled license](https://github.com/lxgw/LxgwWenKai/blob/v1.530/OFL.txt)

## STIX Two Math

The native Studio uses the unmodified STIX Two Math Regular face for formulas. The font is copyright 2001–2021 The STIX Fonts Project Authors and is distributed under the SIL Open Font License 1.1. [Font project](https://github.com/stipub/stixfonts) · [Copyright and license](docs/licenses/STIXTwoMath-OFL.txt)

### Interface fonts

The optional Noto sans-serif and serif choices use regular, offline subsets of Google Noto CJK SC. The sources are [Noto Sans CJK SC 2.004](https://github.com/notofonts/noto-cjk/tree/523d033d6cb47f4a80c58a35753646f5c3608a78) (© 2014–2021 Adobe) and [Noto Serif CJK SC 2.003](https://github.com/notofonts/noto-cjk/tree/9b0f1436e455d902de067a2501422e5dc71ad16b) (© 2017–2024 Adobe). The CJK subsets retain supported GB 2312 characters, punctuation and characters used in the Studio UI. The original WenKai provides fallback for additional characters in user data. [CJK license](docs/licenses/NotoCJK-OFL.txt)

The Latin and Ukrainian companion faces were instantiated at normal width and weight 400, then subset, from [Noto Sans](https://github.com/google/fonts/tree/1179807583d55291a13604e30b6affd988d08bb4/ofl/notosans) and [Noto Serif](https://github.com/google/fonts/tree/1179807583d55291a13604e30b6affd988d08bb4/ofl/notoserif), copyright The Noto Project Authors. The modified faces use internal HIVE family names. [Latin and Cyrillic license](docs/licenses/NotoLatin-OFL.txt)

[ZCOOL XiaoWei Regular](https://github.com/google/fonts/tree/1179807583d55291a13604e30b6affd988d08bb4/ofl/zcoolxiaowei), copyright 2018 The ZCOOL XiaoWei Project Authors, is included unmodified. Its SHA-256 is `a42b620140f493db42f741351dfbf343c0936d58588ee8004b8b2a218d997ff1`. [ZCOOL license](docs/licenses/ZCOOLXiaoWei-OFL.txt)

### Fonts of the egui toolkit

The interface toolkit embeds Ubuntu Light, Hack and its own icon font as fallbacks. [Ubuntu font license](docs/licenses/UbuntuLight-UFL.txt) · [Hack license](docs/licenses/Hack-LICENSE.txt) · [Icon font license](docs/licenses/egui-icons-LICENSE.txt)

## Local cyclohexane model

Teacher · [DeepModeling Community DPA-3.2-5M](https://huggingface.co/deepmodelingcommunity/DPA-3.2-5M), OMol25 branch, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The fixed weights in `cyclohexane.bin` were adapted by distillation, DFT fitting and L-BFGS refinement. See [model notes](docs/deepmd-cyclohexane.md). The runtime is an independent Rust implementation.
