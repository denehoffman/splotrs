# Changelog

## [0.2.2](https://github.com/denehoffman/splotrs/compare/splotrs-v0.2.1...splotrs-v0.2.2) (2026-12-15)


### Features

* Support analytic gradients and sWeights from existing fits ([69fabb7](https://github.com/denehoffman/splotrs/commit/69fabb783215e1d28f8d924037506f1c896d5e92))

## [0.2.1](https://github.com/denehoffman/splotrs/compare/splotrs-v0.2.0...splotrs-v0.2.1) (2026-12-14)


### Bug Fixes

* **ci:** Skip unsupported free-threaded Python 3.14 wheels on 32-bit targets ([d87b8ef](https://github.com/denehoffman/splotrs/commit/d87b8efd673f780a0d9864203182c3363d36c57a))

## [0.2.0](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.5...splotrs-v0.2.0) (2026-12-14)


### ⚠ BREAKING CHANGES

* **deps:** upgrade to ganesh 0.32.2 and PyO3 0.30

### Bug Fixes

* **ci:** Check types in the built project environment ([24981b6](https://github.com/denehoffman/splotrs/commit/24981b6e3852e6d86d21967b81031bda0be59945))


### Miscellaneous Chores

* **deps:** Upgrade to ganesh 0.32.2 and PyO3 0.30 ([1d63f25](https://github.com/denehoffman/splotrs/commit/1d63f25257e188b109b6ce590a10757fd45ecf25))

## [0.1.5](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.4...splotrs-v0.1.5) (2026-08-05)


### Bug Fixes

* Simplify type hinting and allow for f32 array inputs ([af7cf34](https://github.com/denehoffman/splotrs/commit/af7cf34d4b0e4181028363b0ca3f0ddd0b1094c2))

## [0.1.4](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.3...splotrs-v0.1.4) (2026-08-04)


### Bug Fixes

* Bump for release ([86ae452](https://github.com/denehoffman/splotrs/commit/86ae452881f9a88d4be953964b01004376b55297))


### Performance Improvements

* Use batched evaluations to make splotrs faster (around 2x in my use cases) ([92de962](https://github.com/denehoffman/splotrs/commit/92de962f1e82a195453c89a956ceaec7216568f7))

## [0.1.3](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.2...splotrs-v0.1.3) (2026-07-22)


### Bug Fixes

* Initialize yields from event weight sum ([4f776f1](https://github.com/denehoffman/splotrs/commit/4f776f1c318c814b9ef9f2ba8630c11c58aee6ea))

## [0.1.2](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.1...splotrs-v0.1.2) (2026-07-22)


### Bug Fixes

* Ensure stub files are included in distribution ([c934cf8](https://github.com/denehoffman/splotrs/commit/c934cf8d488e0aeb3a9ac08d0e925eb86f28822f))

## [0.1.1](https://github.com/denehoffman/splotrs/compare/splotrs-v0.1.0...splotrs-v0.1.1) (2026-07-21)


### Features

* Implement sPlot fitting library ([0b2c6e7](https://github.com/denehoffman/splotrs/commit/0b2c6e74d911cbc26825f9fe9850b2c6ba691cce))


### Bug Fixes

* Remove CI workflow ([17f7f04](https://github.com/denehoffman/splotrs/commit/17f7f04f20b2e2a45be01c26d46127c2cb46a5aa))
