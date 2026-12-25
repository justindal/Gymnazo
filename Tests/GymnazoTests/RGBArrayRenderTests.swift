import CoreGraphics
import MLX
import Testing

@testable import Gymnazo

@Suite("rgb_array rendering", .serialized)
struct RGBArrayRenderTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let id: String
        let size: (width: Int, height: Int)?
        var testDescription: String { id }
    }

    static let cases: [Case] = [
        Case(id: "CartPole", size: (600, 400)),
        Case(id: "MountainCar", size: (600, 400)),
        Case(id: "MountainCarContinuous", size: (600, 400)),
        Case(id: "Acrobot", size: (500, 500)),
        Case(id: "Drone", size: (500, 500)),
        Case(id: "Pendulum", size: (500, 500)),
        Case(id: "FrozenLake", size: (256, 256)),
        Case(id: "FrozenLake8x8", size: (512, 512)),
        Case(id: "Taxi", size: (340, 360)),
        Case(id: "CliffWalking", size: (640, 240)),
        Case(id: "KeyDoor", size: (440, 440)),
        Case(id: "Blackjack", size: (600, 500)),
        Case(id: "LunarLander", size: (600, 400)),
        Case(id: "LunarLanderContinuous", size: (600, 400)),
        Case(id: "MetroRunner-v0", size: (600, 400)),
        Case(id: "BrickBreaker", size: (600, 400)),
        Case(id: "FlappyBird", size: nil),
        Case(id: "Snake", size: nil),
        Case(id: "Minesweeper", size: (290, 290)),
        Case(id: "2048", size: nil),
        Case(id: "FallingBlocks", size: (390, 420)),
        Case(id: "CarRacing", size: nil),
        Case(id: "CarRacingDiscrete", size: nil),
    ]

    @Test(arguments: cases)
    @MainActor
    func rendersFrameAfterReset(_ testCase: Case) async throws {
        var env = try await Gymnazo.make(testCase.id, options: ["render_mode": "rgb_array"])
        _ = try env.reset(seed: 7)
        let image = try #require(try env.render()?.image)
        if let size = testCase.size {
            #expect(image.width == size.width)
            #expect(image.height == size.height)
        }
        let pixels = try #require(image.toMLXArray())
        #expect(pixels.shape == [image.height, image.width, 3])
        env.close()
    }

    static func action(for id: String) -> MLXArray {
        switch id {
        case "Pendulum": return MLXArray([Float(2)])
        case "MountainCar", "Acrobot", "FrozenLake", "LunarLander": return MLXArray(Int32(2))
        case "CliffWalking": return MLXArray(Int32(0))
        default: return MLXArray(Int32(1))
        }
    }

    @Test(arguments: [
        "CartPole", "MountainCar", "Acrobot", "Pendulum", "FrozenLake", "CliffWalking", "LunarLander",
    ])
    @MainActor
    func frameChangesAfterStep(_ id: String) async throws {
        let action = Self.action(for: id)
        var env = try await Gymnazo.make(
            id,
            options: id == "FrozenLake"
                ? ["render_mode": "rgb_array", "is_slippery": false]
                : ["render_mode": "rgb_array"]
        )
        _ = try env.reset(seed: 3)
        let before = try #require(try env.render()?.image?.rgbBytes())
        for _ in 0..<3 {
            _ = try env.step(action)
        }
        let after = try #require(try env.render()?.image?.rgbBytes())
        #expect(before != after)
        env.close()
    }

    @Test
    @MainActor
    func renderingIsDeterministicForSameState() async throws {
        var first = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array"])
        var second = try await Gymnazo.make("CartPole", options: ["render_mode": "rgb_array"])
        _ = try first.reset(seed: 11)
        _ = try second.reset(seed: 11)
        let a = try #require(try first.render()?.image?.rgbBytes())
        let b = try #require(try second.render()?.image?.rgbBytes())
        #expect(a == b)
    }

    @Test
    func renderingWorksOffTheMainActor() async throws {
        let bytes = await Task.detached { () -> Int? in
            var env = CartPole(renderMode: .rgbArray)
            _ = try? env.reset(seed: 1)
            return (try? env.render())??.image?.width
        }.value
        #expect(bytes == 600)
    }
}
