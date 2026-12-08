import CoreGraphics
import MLX
import Testing

@testable import Gymnazo

@Suite("AddWhiteNoise and ObstructView")
struct RenderNoiseWrapperTests {
    private func differingPixels(_ a: CGImage, _ b: CGImage) -> Int {
        let x = a.rgbBytes()!
        let y = b.rgbBytes()!
        var count = 0
        for pixel in 0..<(x.count / 3) {
            let base: Int = pixel * 3
            if x[base] != y[base] || x[base + 1] != y[base + 1] || x[base + 2] != y[base + 2] {
                count += 1
            }
        }
        return count
    }

    @Test
    func requiresRGBArrayAndValidProbability() {
        #expect(throws: GymnazoError.self) {
            _ = try AddWhiteNoise(env: CartPole(renderMode: .human), probabilityOfNoisePerStep: 0.5)
        }
        #expect(throws: GymnazoError.self) {
            _ = try AddWhiteNoise(env: CartPole(renderMode: .rgbArray), probabilityOfNoisePerStep: 1.5)
        }
        #expect(throws: GymnazoError.self) {
            _ = try ObstructView(env: CartPole(renderMode: .rgbArray), obstructedPixelsRatio: -0.1)
        }
    }

    @Test
    func whiteNoiseReplacesFramesAtTheGivenRate() throws {
        var clean = CartPole(renderMode: .rgbArray)
        _ = try clean.reset(seed: 0)
        let reference = try #require(try clean.render()?.image)

        var never = try CartPole(renderMode: .rgbArray).whiteNoised(probabilityOfNoisePerStep: 0)
        _ = try never.reset(seed: 0)
        #expect(differingPixels(try #require(try never.render()?.image), reference) == 0)

        var always = try CartPole(renderMode: .rgbArray)
            .whiteNoised(probabilityOfNoisePerStep: 1, isNoiseGrayscale: true)
        _ = try always.reset(seed: 0)
        let noisy = try #require(try always.render()?.image)
        #expect(noisy.width == reference.width && noisy.height == reference.height)
        #expect(differingPixels(noisy, reference) > reference.width * reference.height / 2)
        let bytes = noisy.rgbBytes()!
        #expect(bytes[0] == bytes[1] && bytes[1] == bytes[2])
    }

    @Test
    func obstructViewCoversTheRequestedShare() throws {
        var clean = CartPole(renderMode: .rgbArray)
        _ = try clean.reset(seed: 0)
        let reference = try #require(try clean.render()?.image)
        let total = reference.width * reference.height

        var env = try CartPole(renderMode: .rgbArray).viewObstructed(obstructedPixelsRatio: 0.25)
        _ = try env.reset(seed: 0)
        let obstructed = try #require(try env.render()?.image)
        let changed = differingPixels(obstructed, reference)
        #expect(changed <= total / 4)
        #expect(changed > total / 5)
    }

    @Test
    func seededResetsRepeatTheNoise() throws {
        func frame() throws -> [UInt8] {
            var env = try CartPole(renderMode: .rgbArray).viewObstructed(obstructedPixelsRatio: 0.1)
            _ = try env.reset(seed: 42)
            return try #require(try env.render()?.image?.rgbBytes())
        }
        #expect(try frame() == frame())
    }

    @Test
    func noisyFramesFeedRenderObservations() throws {
        var env = try AddRenderObservation(
            env: CartPole(renderMode: .rgbArray).whiteNoised(probabilityOfNoisePerStep: 1))
        let reset = try env.reset(seed: 0)
        #expect(env.observationSpace.contains(reset.obs))
    }
}
