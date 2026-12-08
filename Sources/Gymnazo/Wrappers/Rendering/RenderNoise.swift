#if canImport(CoreGraphics)
    import CoreGraphics
    import MLX

    /// Shared random state for render-noise wrappers. `render()` is non-mutating,
    /// so the generator lives in a reference box that copies of a wrapper share.
    final class RenderNoiseRandom {
        var generator: SeededGenerator

        init(seed: UInt64?) {
            generator = SeededGenerator(seed: seed ?? UInt64.random(in: 0...UInt64.max))
        }

        func reseed(_ seed: UInt64) {
            // Offset the env seed so the noise stream differs from the env's own.
            generator = SeededGenerator(seed: seed ^ 0x5DEE_CE66_D1CE_4E5B)
        }

        func unit() -> Double {
            Double(generator.next() >> 11) / Double(1 << 53)
        }

        func byte() -> UInt8 {
            UInt8(truncatingIfNeeded: generator.next() >> 56)
        }
    }

    /// Builds an sRGB image from `[height * width * 3]` RGB bytes.
    func makeRGBImage(_ rgb: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0..<(width * height) {
            rgba[pixel * 4] = rgb[pixel * 3]
            rgba[pixel * 4 + 1] = rgb[pixel * 3 + 1]
            rgba[pixel * 4 + 2] = rgb[pixel * 3 + 2]
        }
        return rgba.withUnsafeMutableBytes { buffer -> CGImage? in
            CGContext(
                data: buffer.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )?.makeImage()
        }
    }

    private func requireRGBArray(_ env: any Env, wrapper: String) throws {
        guard env.renderMode == .rgbArray else {
            throw GymnazoError.invalidConfiguration(
                "\(wrapper) requires render_mode \"rgb_array\", got \(env.renderMode?.rawValue ?? "nil")."
            )
        }
    }

    private func requireProbability(_ value: Double, name: String) throws {
        guard (0...1).contains(value) else {
            throw GymnazoError.invalidConfiguration("\(name) must be in [0, 1], got \(value).")
        }
    }

    /// Replaces the whole rendered frame with white noise at random steps, mirroring
    /// Gymnasium's `AddWhiteNoise`.
    ///
    /// Each ``render()`` call returns a frame of random pixels with probability
    /// ``probabilityOfNoisePerStep``, and the wrapped frame otherwise. Combined with
    /// ``AddRenderObservation`` this makes pixel observations noisy, which turns the
    /// task into a partially observable one.
    ///
    /// ```swift
    /// var env = try AddWhiteNoise(env: CartPole(renderMode: .rgbArray), probabilityOfNoisePerStep: 0.1)
    /// ```
    ///
    /// The noise generator is reseeded from the reset seed, so seeded runs repeat.
    public struct AddWhiteNoise: Wrapper {
        public var env: any Env
        /// The chance that a rendered frame is replaced with noise.
        public let probabilityOfNoisePerStep: Double
        /// Whether noise pixels are gray (equal R, G and B) instead of colored.
        public let isNoiseGrayscale: Bool
        private let random: RenderNoiseRandom

        /// Creates a white-noise wrapper.
        ///
        /// - Parameters:
        ///   - env: Environment created with `render_mode: "rgb_array"`.
        ///   - probabilityOfNoisePerStep: Chance in `[0, 1]` that a frame is replaced with noise.
        ///   - isNoiseGrayscale: Use gray noise instead of colored noise.
        ///   - seed: Seed for the noise before the first seeded reset.
        /// - Throws: If the render mode is not `rgb_array` or the probability is outside `[0, 1]`.
        public init(
            env: any Env,
            probabilityOfNoisePerStep: Double,
            isNoiseGrayscale: Bool = false,
            seed: UInt64? = nil
        ) throws {
            try requireRGBArray(env, wrapper: "AddWhiteNoise")
            try requireProbability(probabilityOfNoisePerStep, name: "probabilityOfNoisePerStep")
            self.env = env
            self.probabilityOfNoisePerStep = probabilityOfNoisePerStep
            self.isNoiseGrayscale = isNoiseGrayscale
            self.random = RenderNoiseRandom(seed: seed)
        }

        public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            if let seed { random.reseed(seed) }
            return try env.reset(seed: seed, options: options)
        }

        /// Returns the wrapped frame, or a frame of noise with ``probabilityOfNoisePerStep``.
        public func render() throws -> RenderOutput? {
            guard let output = try env.render() else { return nil }
            guard let image = output.image else { return output }
            guard random.unit() < probabilityOfNoisePerStep else { return output }
            let count = image.width * image.height
            var rgb = [UInt8](repeating: 0, count: count * 3)
            for pixel in 0..<count {
                if isNoiseGrayscale {
                    let value = random.byte()
                    rgb[pixel * 3] = value
                    rgb[pixel * 3 + 1] = value
                    rgb[pixel * 3 + 2] = value
                } else {
                    rgb[pixel * 3] = random.byte()
                    rgb[pixel * 3 + 1] = random.byte()
                    rgb[pixel * 3 + 2] = random.byte()
                }
            }
            guard let noise = makeRGBImage(rgb, width: image.width, height: image.height) else {
                throw GymnazoError.invalidState("AddWhiteNoise could not create a noise frame.")
            }
            return .rgbArray(noise)
        }
    }

    /// Covers a fixed share of each rendered frame's pixels with noise, mirroring
    /// Gymnasium's `ObstructView`.
    ///
    /// Every ``render()`` call picks `Int(width * height * obstructedPixelsRatio)`
    /// distinct pixels at random and replaces them with random colors.
    ///
    /// ```swift
    /// var env = try ObstructView(env: CartPole(renderMode: .rgbArray), obstructedPixelsRatio: 0.2)
    /// ```
    ///
    /// The noise generator is reseeded from the reset seed, so seeded runs repeat.
    public struct ObstructView: Wrapper {
        public var env: any Env
        /// The share of pixels in `[0, 1]` replaced with noise in each frame.
        public let obstructedPixelsRatio: Double
        /// Whether noise pixels are gray (equal R, G and B) instead of colored.
        public let isNoiseGrayscale: Bool
        private let random: RenderNoiseRandom

        /// Creates a view-obstructing wrapper.
        ///
        /// - Parameters:
        ///   - env: Environment created with `render_mode: "rgb_array"`.
        ///   - obstructedPixelsRatio: Share of pixels in `[0, 1]` to replace with noise.
        ///   - isNoiseGrayscale: Use gray noise instead of colored noise.
        ///   - seed: Seed for the noise before the first seeded reset.
        /// - Throws: If the render mode is not `rgb_array` or the ratio is outside `[0, 1]`.
        public init(
            env: any Env,
            obstructedPixelsRatio: Double,
            isNoiseGrayscale: Bool = false,
            seed: UInt64? = nil
        ) throws {
            try requireRGBArray(env, wrapper: "ObstructView")
            try requireProbability(obstructedPixelsRatio, name: "obstructedPixelsRatio")
            self.env = env
            self.obstructedPixelsRatio = obstructedPixelsRatio
            self.isNoiseGrayscale = isNoiseGrayscale
            self.random = RenderNoiseRandom(seed: seed)
        }

        public mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
            if let seed { random.reseed(seed) }
            return try env.reset(seed: seed, options: options)
        }

        /// Returns the wrapped frame with a random share of its pixels replaced by noise.
        public func render() throws -> RenderOutput? {
            guard let output = try env.render() else { return nil }
            guard let image = output.image else { return output }
            guard var rgb = image.rgbBytes() else {
                throw GymnazoError.invalidState("ObstructView could not read the rendered frame.")
            }
            let count = image.width * image.height
            let obstructed = Int(Double(count) * obstructedPixelsRatio)
            // Partial Fisher-Yates: the first `obstructed` entries are distinct random pixels.
            var order = Array(0..<count)
            for slot in 0..<obstructed {
                let pick = slot + Int(random.generator.next() % UInt64(count - slot))
                order.swapAt(slot, pick)
                let pixel = order[slot]
                if isNoiseGrayscale {
                    let value = random.byte()
                    rgb[pixel * 3] = value
                    rgb[pixel * 3 + 1] = value
                    rgb[pixel * 3 + 2] = value
                } else {
                    rgb[pixel * 3] = random.byte()
                    rgb[pixel * 3 + 1] = random.byte()
                    rgb[pixel * 3 + 2] = random.byte()
                }
            }
            guard let obstructedImage = makeRGBImage(rgb, width: image.width, height: image.height)
            else {
                throw GymnazoError.invalidState("ObstructView could not create the obstructed frame.")
            }
            return .rgbArray(obstructedImage)
        }
    }

    extension Env {
        /// Wraps the environment in ``AddWhiteNoise``.
        public func whiteNoised(
            probabilityOfNoisePerStep: Double,
            isNoiseGrayscale: Bool = false,
            seed: UInt64? = nil
        ) throws -> AddWhiteNoise {
            try AddWhiteNoise(
                env: self,
                probabilityOfNoisePerStep: probabilityOfNoisePerStep,
                isNoiseGrayscale: isNoiseGrayscale,
                seed: seed
            )
        }

        /// Wraps the environment in ``ObstructView``.
        public func viewObstructed(
            obstructedPixelsRatio: Double,
            isNoiseGrayscale: Bool = false,
            seed: UInt64? = nil
        ) throws -> ObstructView {
            try ObstructView(
                env: self,
                obstructedPixelsRatio: obstructedPixelsRatio,
                isNoiseGrayscale: isNoiseGrayscale,
                seed: seed
            )
        }
    }
#endif
