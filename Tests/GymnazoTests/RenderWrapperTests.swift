import CoreGraphics
import MLX
import Testing

@testable import Gymnazo

@Suite("Render wrappers")
struct RenderWrapperTests {
    @Test
    func humanRenderingPublishesAFramePerResetAndStep() throws {
        let stream = FrameStream()
        var env = try CartPole(renderMode: .rgbArray).humanRendered(stream: stream)
        #expect(env.renderMode == .human)

        _ = try env.reset(seed: 0)
        for _ in 0..<4 {
            _ = try env.step(MLXArray(Int32(1)))
        }
        #expect(stream.frameCount == 5)
        #expect(stream.latestFrame?.width == 600)
        #expect(try env.render() == nil)
        env.close()
    }

    @Test
    func frameStreamYieldsLatestFrameToSubscribers() async throws {
        let stream = FrameStream()
        var env = CartPole(renderMode: .rgbArray)
        _ = try env.reset(seed: 0)
        let frame = try #require(try env.render()?.image)
        stream.publish(frame)

        var iterator = stream.frames().makeAsyncIterator()
        let first = await iterator.next()
        #expect(first?.width == frame.width)
        stream.finish()
        #expect(await iterator.next() == nil)
    }

    @Test
    func humanRenderingRequiresRGBArray() {
        #expect(throws: GymnazoError.self) {
            _ = try HumanRendering(env: CartPole(renderMode: .human))
        }
    }

    @Test
    func addRenderObservationReturnsPixels() throws {
        var env = try AddRenderObservation(env: CartPole(renderMode: .rgbArray))
        let space = try #require(env.observationSpace as? Box)
        #expect(space.shape == [400, 600, 3])

        let reset = try env.reset(seed: 0)
        #expect(reset.obs.shape == [400, 600, 3])
        #expect(reset.obs.dtype == .uint8)
        let step = try env.step(MLXArray(Int32(0)))
        #expect(step.obs.shape == [400, 600, 3])
        #expect(step.reward == 1)
    }

    @Test
    func addRenderObservationRejectsDictionaryMode() {
        #expect(throws: GymnazoError.self) {
            _ = try AddRenderObservation(env: CartPole(renderMode: .rgbArray), renderOnly: false)
        }
    }

    @Test
    func renderCollectionPopsAndResetsLikeGymnasium() throws {
        var popping = CartPole(renderMode: .rgbArray).collectingRenders()
        _ = try popping.reset(seed: 0)
        _ = try popping.step(MLXArray(Int32(1)))
        guard case .collection(let frames)? = try popping.render() else {
            Issue.record("Expected a collection")
            return
        }
        #expect(frames.count == 2)
        #expect(popping.frames.isEmpty)

        var keeping = CartPole(renderMode: .rgbArray)
            .collectingRenders(popFrames: false, resetClean: false)
        _ = try keeping.reset(seed: 0)
        _ = try keeping.step(MLXArray(Int32(1)))
        _ = try keeping.render()
        #expect(keeping.frames.count == 2)
        _ = try keeping.reset(seed: 1)
        #expect(keeping.frames.count == 3)
        #expect(keeping.takeFrames().count == 3)
        #expect(keeping.frames.isEmpty)
    }
}
