import MLX
import Testing

@testable import Gymnazo

@MainActor
@Suite("PlaySession and PlayPlot")
struct PlaySessionTests {
    private let keys: [Set<Character>: MLXArray] = [
        ["a"]: MLXArray(Int32(0)),
        ["d"]: MLXArray(Int32(1)),
    ]

    @Test
    func requiresRGBArray() {
        #expect(throws: GymnazoError.self) {
            _ = try PlaySession(env: CartPole(), keysToAction: keys, noop: MLXArray(Int32(0)))
        }
    }

    @Test
    func heldKeysPickTheAction() throws {
        var actions: [Int32] = []
        let session = try PlaySession(
            env: CartPole(renderMode: .rgbArray), keysToAction: keys,
            noop: MLXArray(Int32(0)), seed: 0
        ) { actions.append($0.action.item(Int32.self)) }
        #expect(session.frame != nil)

        session.keyDown("D")
        try session.tick()
        session.keyUp("d")
        try session.tick()
        session.keyDown("a")
        session.keyDown("d")
        try session.tick()
        #expect(actions == [1, 0, 0])
        #expect(session.episodeSteps == 3)
    }

    @Test
    func waitOnPlayerHoldsUntilAKeyIsDown() throws {
        let session = try PlaySession(
            env: CartPole(renderMode: .rgbArray), keysToAction: keys,
            noop: MLXArray(Int32(0)), waitOnPlayer: true)
        #expect(try session.tick() == nil)
        session.keyDown("a")
        #expect(try session.tick() != nil)
    }

    @Test
    func resetsWhenTheEpisodeEnds() throws {
        let session = try PlaySession(
            env: try CartPole(renderMode: .rgbArray).timeLimited(5), keysToAction: keys,
            noop: MLXArray(Int32(0)), seed: 0)
        for _ in 0..<5 {
            try session.tick()
        }
        #expect(session.completedEpisodes == 1)
        #expect(session.episodeSteps == 0)
    }

    @Test
    func playPlotKeepsTheHorizon() throws {
        let plot = PlayPlot(horizon: 3, names: ["reward", "action"]) { transition in
            [transition.reward, Double(transition.action.item(Int32.self))]
        }
        let session = try PlaySession(
            env: CartPole(renderMode: .rgbArray), keysToAction: keys,
            noop: MLXArray(Int32(1)), seed: 0, callback: plot.record)
        for _ in 0..<5 {
            try session.tick()
        }
        #expect(plot.recordedSteps == 5)
        #expect(plot.series[0] == [1, 1, 1])
        #expect(plot.series[1] == [1, 1, 1])
    }
}
