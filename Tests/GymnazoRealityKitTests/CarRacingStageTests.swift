import Gymnazo
import MLX
import Testing

@testable import GymnazoRealityKit

@Suite("CarRacing 3D view", .serialized)
@MainActor
struct CarRacingStageTests {
    @Test
    func drawsTheCarDriving() throws {
        var env = CarRacing()
        defer { env.close() }
        _ = try env.reset(seed: 7)
        let stage = CarRacingStage()
        let renderer = try OffscreenRenderer(root: stage.root, camera: stage.camera)
        stage.show(try #require(env.currentSnapshot))
        let start = try renderer.draw()
        #expect(Set(start).count > 50)

        for _ in 0..<40 { _ = try env.step(MLXArray([Float(0.2), 0.5, 0])) }
        stage.show(try #require(env.currentSnapshot))
        #expect(try renderer.draw() != start)
    }

    @Test
    func rebuildsTheTrackOnlyWhenItChanges() throws {
        var env = CarRacing()
        defer { env.close() }
        let stage = CarRacingStage()
        _ = try env.reset(seed: 7)
        for _ in 0..<5 {
            _ = try env.step(MLXArray([Float(0), 0.5, 0]))
            stage.show(try #require(env.currentSnapshot))
        }
        #expect(stage.trackCount == 1)

        _ = try env.reset(seed: 8)
        stage.show(try #require(env.currentSnapshot))
        #expect(stage.trackCount == 2)
    }

    @Test
    func followsTheCar() throws {
        var env = CarRacing()
        defer { env.close() }
        _ = try env.reset(seed: 7)
        for _ in 0..<40 { _ = try env.step(MLXArray([Float(-0.3), 0.5, 0])) }
        let snapshot = try #require(env.currentSnapshot)
        let stage = CarRacingStage()
        stage.show(snapshot)

        // The car is straight ahead of the camera, which stands behind and above it.
        let car = SIMD3(snapshot.carX, 0, -snapshot.carY)
        let seen = stage.camera.convert(position: car, from: nil)
        #expect(abs(seen.x) < 0.01)
        #expect(seen.z < -8)
        #expect(stage.camera.position(relativeTo: nil).y > 5)
    }
}
