import MLX
import Testing

@testable import Gymnazo

private struct DepthEnv: Env {
    var actionSpace: any Space = Discrete(n: 2)
    var observationSpace: any Space = Box(low: 0, high: 1, shape: [1])
    var spec: EnvSpec?
    var renderMode: RenderMode? = .depthArray
    private var t: Float = 0

    mutating func step(_ action: MLXArray) throws -> Step {
        t += 1
        return Step(obs: MLXArray([0] as [Float]), reward: 0, terminated: false, truncated: false)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        t = 0
        return Reset(obs: MLXArray([0] as [Float]))
    }

    func render() throws -> RenderOutput? {
        guard renderMode == .depthArray else { return nil }
        return .depthArray(MLX.full([2, 3], values: MLXArray(t)))
    }

    mutating func close() {}
}

@Suite("rgb_array_list and depth_array render modes")
struct ListRenderModeTests {
    @Test
    func parsesGymnasiumModeStrings() {
        #expect(RenderMode(rawValue: "rgb_array_list") == .rgbArrayList)
        #expect(RenderMode(rawValue: "depth_array") == .depthArray)
        #expect(RenderMode(rawValue: "depth_array_list") == .depthArrayList)
        #expect(RenderMode.rgbArrayList.collectedMode == .rgbArray)
        #expect(RenderMode.depthArrayList.collectedMode == .depthArray)
        #expect(RenderMode.rgbArray.collectedMode == nil)
    }

    @Test
    func makeWithRGBArrayListCollectsFrames() async throws {
        var env = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array_list"])
        #expect(env.renderMode == .rgbArrayList)
        #expect(env.unwrapped.renderMode == .rgbArray)
        #expect(env.spec?.options["render_mode"] as? String == "rgb_array_list")

        _ = try env.reset(seed: 0)
        for _ in 0..<3 {
            _ = try env.step(MLXArray(Int32(0)))
        }
        guard case .collection(let frames) = try env.render() else {
            Issue.record("Expected a frame collection")
            return
        }
        #expect(frames.count == 4)
        #expect(frames.allSatisfy { $0.image != nil })
        guard case .collection(let empty) = try env.render() else {
            Issue.record("Expected a frame collection")
            return
        }
        #expect(empty.isEmpty)
    }

    @Test
    func makeWithRenderModeEnumValue() async throws {
        let env = try await Gymnazo.make("CartPole", options: ["render_mode": RenderMode.rgbArrayList])
        #expect(env.renderMode == .rgbArrayList)
    }

    @Test
    func renderCollectionGathersDepthFrames() throws {
        var env = RenderCollection(env: DepthEnv())
        _ = try env.reset(seed: 0, options: nil)
        _ = try env.step(MLXArray(Int32(0)))
        guard case .collection(let frames) = try env.render() else {
            Issue.record("Expected a frame collection")
            return
        }
        #expect(frames.count == 2)
        guard case .depthArray(let depth) = frames[1] else {
            Issue.record("Expected a depth frame")
            return
        }
        #expect(depth.shape == [2, 3])
        #expect(depth.max().item(Float.self) == 1)
    }
}
