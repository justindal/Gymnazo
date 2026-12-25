import Foundation
import Gymnazo
import RealityKit

/// A ``MetroRunnerSnapshot`` seen from behind the runner.
@MainActor
final class MetroRunnerStage: Stage {
    let root = Entity()
    let camera = PerspectiveCamera()

    private static let sleeperSpacing: Float = 20

    private let sleepers = Entity()
    private let runner = MetroRunnerFigure()
    /// Models by piece. Those a frame doesn't need stay hidden for later frames.
    private var models: [MetroRunnerPiece: [Entity]] = [:]

    init() {
        root.addSky(SceneColor(163, 205, 228), radius: 2_000)
        root.addSun(from: [70, 130, 60], shadowDistance: 400)
        camera.camera.near = 1
        camera.camera.far = 4_000
        root.addChild(camera)
        root.addChild(runner.root)
        addTrack()
    }

    private func addTrack() {
        // Reaches past the sky, so that its edges don't show.
        root.addBox(from: [-2_500, -2, -2_500], to: [2_500, -1, 2_500], SceneColor(132, 138, 126))
        root.addBox(from: [-36, -1, -1_500], to: [36, 0, 200], SceneColor(92, 88, 84))
        for lane in [-20, 0, 20] as [Float] {
            for rail in [-5.9, 5.1] as [Float] {
                root.addBox(
                    from: [lane + rail, 0.3, -1_500],
                    to: [lane + rail + 0.8, 1, 200],
                    SceneColor(190, 192, 200)
                )
            }
        }

        var planks: [[SIMD3<Float>]] = []
        for lane in [-20, 0, 20] as [Float] {
            for index in -4..<45 {
                let y = Float(index) * Self.sleeperSpacing
                planks.append([
                    [lane - 8, y, 0], [lane + 8, y, 0], [lane + 8, y + 3, 0], [lane - 8, y + 3, 0],
                ])
            }
        }
        if let mesh = MeshResource.polygons(planks, height: 0.4) {
            let model = sleepers.addModel(mesh, SceneColor(124, 104, 82))
            model.orientation = simd_quatf(angle: -.pi / 2, axis: [1, 0, 0])
        }
        root.addChild(sleepers)
    }

    func show(_ snapshot: MetroRunnerSnapshot) {
        let distance = Float(snapshot.distance.truncatingRemainder(dividingBy: Double(Self.sleeperSpacing)))
        sleepers.position.z = distance
        place(MetroRunnerPlacement.all(for: snapshot), distance: snapshot.distance)
        runner.show(snapshot)

        let x = Float(snapshot.x) * 0.7
        let y = Float(snapshot.y)
        camera.look(at: [x, y + 10, -60], from: [x, y + 32, 48], relativeTo: nil)
    }

    private func place(_ placements: [MetroRunnerPlacement], distance: Double) {
        var used: [MetroRunnerPiece: Int] = [:]
        for placement in placements {
            let index = used[placement.piece, default: 0]
            used[placement.piece] = index + 1
            let model = model(for: placement.piece, at: index)
            model.position = placement.position
            model.scale = placement.size
            model.isEnabled = true
            switch placement.piece {
            case .coin, .pickup:
                // Turns with the distance, so a paused run stands still.
                let turn = (distance / 60).truncatingRemainder(dividingBy: 1) * 2 * .pi
                model.orientation = simd_quatf(angle: Float(turn), axis: [0, 1, 0])
            default: break
            }
        }
        for (piece, models) in models {
            for model in models.dropFirst(used[piece, default: 0]) { model.isEnabled = false }
        }
    }

    private func model(for piece: MetroRunnerPiece, at index: Int) -> Entity {
        if let existing = models[piece], index < existing.count { return existing[index] }
        let model = models[piece]?.first?.clone(recursive: true) ?? MetroRunnerModels.model(for: piece)
        models[piece, default: []].append(model)
        root.addChild(model)
        return model
    }

    /// The number of objects along the track that are on show.
    var visibleModelCount: Int {
        models.values.joined().count { $0.isEnabled }
    }
}

/// The runner, about 10 units tall and standing on its origin.
@MainActor
private final class MetroRunnerFigure {
    let root = Entity()

    private let body = Entity()
    private let ball: ModelEntity
    private let shirt: ModelEntity
    private var legs: [Entity] = []
    private var arms: [Entity] = []
    private let pogo = Entity()
    private let jetpack = Entity()
    private var isDead = false

    private static let shirtColor = SceneColor(250, 205, 50)
    private static let crashedColor = SceneColor(225, 60, 45)

    init() {
        let skin = SceneColor(222, 164, 120)
        let trousers = SceneColor(34, 62, 88)
        ball = root.addModel(.generateSphere(radius: 2.4), Self.shirtColor, at: [0, 2.4, 0])
        shirt = body.addBox(from: [-1.9, 4, -1], to: [1.9, 7.6, 1], cornerRadius: 0.6, Self.shirtColor)
        body.addModel(.generateSphere(radius: 1.4), skin, at: [0, 9, 0])
        let cap = body.addModel(.generateSphere(radius: 1.5), SceneColor(190, 56, 46), at: [0, 9.4, 0.1])
        cap.scale = [1, 0.75, 1]

        for side in [-1, 1] as [Float] {
            let leg = Entity()
            leg.position = [side * 0.95, 4.2, 0]
            leg.addBox(from: [-0.7, -4.2, -0.7], to: [0.7, 0, 0.7], cornerRadius: 0.3, trousers)
            legs.append(leg)
            let arm = Entity()
            arm.position = [side * 2.4, 7.3, 0]
            arm.addBox(from: [-0.5, -3.2, -0.5], to: [0.5, 0, 0.5], cornerRadius: 0.3, skin)
            arms.append(arm)
        }
        (legs + arms).forEach { body.addChild($0) }

        pogo.addModel(.generateCylinder(height: 6, radius: 0.4), SceneColor(80, 220, 190), at: [0, 0, 1.4])
        body.addChild(pogo)
        for x in [-0.9, 0.9] as [Float] {
            jetpack.addModel(
                .generateCylinder(height: 3, radius: 0.75), SceneColor(170, 176, 186), at: [x, 6, 1.6])
            let flame = jetpack.addModel(
                .generateCone(height: 3, radius: 0.7), SceneColor(255, 150, 40), at: [x, 3, 1.6])
            flame.model?.materials = [SceneColor(255, 150, 40).unlitMaterial]
            flame.orientation = simd_quatf(angle: .pi, axis: [1, 0, 0])
        }
        body.addChild(jetpack)

        root.addChild(body)
    }

    func show(_ snapshot: MetroRunnerSnapshot) {
        root.position = [Float(snapshot.x), Float(snapshot.y), 0]
        body.isEnabled = !snapshot.rolling
        ball.isEnabled = snapshot.rolling
        pogo.isEnabled = snapshot.pogo
        jetpack.isEnabled = snapshot.powers[.jetpack, default: 0] > 0

        if snapshot.dead != isDead {
            isDead = snapshot.dead
            let color = isDead ? Self.crashedColor : Self.shirtColor
            for model in [shirt, ball] { model.model?.materials = [color.material()] }
        }

        let stride = Float(sin(snapshot.distance * 0.12)) * 0.7
        let swing = snapshot.grounded ? stride : 0.35
        for (index, side) in [Float(-1), 1].enumerated() {
            legs[index].orientation = simd_quatf(angle: side * swing, axis: [1, 0, 0])
            arms[index].orientation = simd_quatf(angle: -side * swing, axis: [1, 0, 0])
        }
    }
}
