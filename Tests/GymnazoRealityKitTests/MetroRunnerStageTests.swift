import Gymnazo
import MLX
import Testing

@testable import GymnazoRealityKit

@Suite("MetroRunner 3D view", .serialized)
@MainActor
struct MetroRunnerStageTests {
    /// Snapshots of a run that never steers, from the reset to the crash.
    private static func run(seed: UInt64) throws -> [MetroRunnerSnapshot] {
        var env = try MetroRunner()
        defer { env.close() }
        _ = try env.reset(seed: seed)
        var snapshots = [env.currentSnapshot]
        while !env.currentSnapshot.dead, snapshots.count < 400 {
            _ = try env.step(MLXArray(Int32(0)))
            snapshots.append(env.currentSnapshot)
        }
        return snapshots
    }

    @Test
    func placesEntitiesAheadOfTheRunner() throws {
        let snapshot = try #require(try Self.run(seed: 5).dropLast().last)
        let placements = MetroRunnerPlacement.all(for: snapshot)
        let trains = snapshot.entities.filter { $0.kind == .train && $0.z - snapshot.distance < 800 }
        #expect(!trains.isEmpty)
        for train in trains where train.z + train.depth > snapshot.distance - 65 {
            #expect(placements.contains(
                MetroRunnerPlacement(
                    piece: .train,
                    position: [Float(train.x), Float(train.y), Float(snapshot.distance - train.z)],
                    size: [Float(train.width), Float(train.height), Float(train.depth)]
                )))
        }
    }

    @Test
    func buildingsStayInPlace() throws {
        let snapshots = try Self.run(seed: 5)
        /// The buildings' positions along the track, which must not depend on the runner's.
        func buildings(_ snapshot: MetroRunnerSnapshot) -> Set<Int> {
            Set(MetroRunnerPlacement.all(for: snapshot).compactMap { placement in
                guard case .building = placement.piece, placement.position.x > 0 else { return nil }
                return Int((snapshot.distance - Double(placement.position.z)).rounded())
            })
        }
        let first = buildings(snapshots[0])
        let second = buildings(snapshots[1])
        #expect(first.count == 7)
        #expect(first.intersection(second).count >= 6)
    }

    @Test
    func showsEveryPlacementAndHidesTheRest() throws {
        let stage = MetroRunnerStage()
        for snapshot in try Self.run(seed: 5) {
            stage.show(snapshot)
            #expect(stage.visibleModelCount == MetroRunnerPlacement.all(for: snapshot).count)
        }
    }

    @Test
    func drawsTheRun() throws {
        let snapshots = try Self.run(seed: 5)
        let stage = MetroRunnerStage()
        let renderer = try OffscreenRenderer(root: stage.root, camera: stage.camera)
        stage.show(snapshots[0])
        let start = try renderer.draw()
        #expect(Set(start).count > 50)
        #expect(try renderer.draw() == start)
        stage.show(snapshots[snapshots.count / 2])
        #expect(try renderer.draw() != start)
    }

    @Test
    func buildsAModelForEveryKind() {
        for kind in MetroRunnerEntityKind.allCases {
            #expect(!MetroRunnerModels.model(for: .pickup(kind)).children.isEmpty)
        }
        let pieces: [MetroRunnerPiece] = [
            .train, .movingTrain, .platform, .gate, .rampSlope, .rampTop, .lowBarrier, .highBarrier,
            .barrierPost, .pillar, .signal, .dumpster, .bush, .powerbox, .coin, .building(0),
        ]
        for piece in pieces {
            #expect(!MetroRunnerModels.model(for: piece).children.isEmpty)
        }
    }
}
