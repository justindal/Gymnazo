import Gymnazo
import RealityKit

/// Builds the model of each ``MetroRunnerPiece``.
///
/// Apart from coins and pickups, a model is one unit wide, high and deep, so that its
/// placement's size can stretch it: x from -0.5 to 0.5, y from 0 to 1 and z from 0 to -1.
@MainActor
enum MetroRunnerModels {
    static func model(for piece: MetroRunnerPiece) -> Entity {
        let model = Entity()
        switch piece {
        case .train: addTrain(to: model, SceneColor(59, 122, 140))
        case .movingTrain: addTrain(to: model, SceneColor(200, 78, 58), hasHeadlights: true)
        case .platform: addBlock(to: model, SceneColor(140, 140, 148))
        case .gate: addBlock(to: model, SceneColor(110, 110, 116))
        case .rampSlope: addSlope(to: model, SceneColor(173, 145, 92))
        case .rampTop: addBlock(to: model, SceneColor(194, 168, 115))
        case .lowBarrier, .highBarrier: addBarrier(to: model)
        case .barrierPost:
            for x in [-0.5, 0.42] as [Float] {
                model.addBox(from: [x, 0, -0.7], to: [x + 0.08, 1, -0.3], SceneColor(90, 90, 96))
            }
        case .pillar: addBlock(to: model, SceneColor(125, 125, 130))
        case .signal:
            model.addBox(from: [-0.15, 0, -0.65], to: [0.15, 0.7, -0.35], SceneColor(90, 90, 96))
            model.addBox(from: [-0.5, 0.65, -1], to: [0.5, 1, 0], SceneColor(50, 52, 58))
            model.addBox(from: [-0.25, 0.72, 0], to: [0.25, 0.93, 0.03], SceneColor(235, 64, 52))
        case .dumpster:
            model.addBox(from: [-0.5, 0, -1], to: [0.5, 0.85, 0], SceneColor(82, 112, 84))
            model.addBox(from: [-0.53, 0.85, -1.02], to: [0.53, 1, 0.02], SceneColor(56, 78, 60))
        case .bush:
            let bush = model.addModel(
                .generateSphere(radius: 0.5), SceneColor(78, 128, 62), at: [0, 0.45, -0.5])
            bush.scale = [1.05, 1.1, 1.05]
        case .powerbox:
            addBlock(to: model, SceneColor(122, 128, 118))
            model.addBox(from: [-0.2, 0.4, 0], to: [0.2, 0.75, 0.03], SceneColor(240, 200, 60))
        case .coin: addCoin(to: model)
        case .pickup(let kind): addPickup(kind, to: model)
        case .building(let style): addBuilding(style, to: model)
        }
        return model
    }

    private static func addBlock(to model: Entity, _ color: SceneColor) {
        model.addBox(from: [-0.5, 0, -1], to: [0.5, 1, 0], color)
    }

    private static func addTrain(
        to model: Entity,
        _ color: SceneColor,
        hasHeadlights: Bool = false
    ) {
        let glass = SceneColor(36, 44, 54)
        model.addBox(from: [-0.44, 0, -1], to: [0.44, 0.1, 0], SceneColor(48, 48, 54))
        model.addBox(from: [-0.5, 0.1, -1], to: [0.5, 0.96, 0], color)
        model.addBox(from: [-0.42, 0.96, -0.99], to: [0.42, 1, -0.01], SceneColor(205, 208, 212))
        model.addBox(from: [-0.36, 0.52, 0], to: [0.36, 0.84, 0.002], glass)
        model.addBox(from: [-0.505, 0.52, -0.96], to: [0.505, 0.78, -0.04], glass)
        guard hasHeadlights else { return }
        for x in [-0.36, 0.2] as [Float] {
            let light = model.addBox(
                from: [x, 0.24, 0], to: [x + 0.16, 0.36, 0.004], SceneColor(255, 244, 200))
            light.model?.materials = [SceneColor(255, 244, 200).unlitMaterial]
        }
    }

    private static func addSlope(to model: Entity, _ color: SceneColor) {
        // A triangle drawn on its side: the prism's height becomes the ramp's width.
        guard let mesh = MeshResource.polygons([[[0, 0, 0], [1, 0, 0], [1, 1, 0]]], height: 1)
        else { return }
        let slope = model.addModel(mesh, color, at: [-0.5, 0, 0])
        slope.orientation = simd_quatf(angle: .pi / 2, axis: [0, 1, 0])
    }

    private static func addBarrier(to model: Entity) {
        addBlock(to: model, SceneColor(235, 120, 40))
        for x in [-0.36, -0.08, 0.2] as [Float] {
            model.addBox(from: [x, 0.05, 0], to: [x + 0.14, 0.95, 0.02], SceneColor(250, 246, 236))
        }
    }

    private static func addCoin(to model: Entity) {
        let coin = model.addModel(
            .generateCylinder(height: 0.7, radius: 1.9), SceneColor(255, 204, 30))
        coin.model?.materials = [SceneColor(255, 204, 30).material(roughness: 0.4)]
        coin.orientation = simd_quatf(angle: .pi / 2, axis: [1, 0, 0])
    }

    private static func addPickup(_ kind: MetroRunnerEntityKind, to model: Entity) {
        switch kind {
        case .magnet:
            let red = SceneColor(220, 50, 50)
            model.addBox(from: [-2.6, 0.8, -0.8], to: [2.6, 2.6, 0.8], red)
            for x in [-2.6, 1] as [Float] {
                model.addBox(from: [x, -1.4, -0.8], to: [x + 1.6, 0.8, 0.8], red)
                model.addBox(from: [x, -2.6, -0.8], to: [x + 1.6, -1.4, 0.8], SceneColor(230, 230, 235))
            }
        case .sneakers:
            let green = SceneColor(60, 200, 110)
            for x in [-2.2, 0.4] as [Float] {
                model.addBox(from: [x, -1.6, -2.4], to: [x + 1.8, -0.9, 2.4], SceneColor(240, 240, 240))
                model.addBox(from: [x, -0.9, -2.4], to: [x + 1.8, 0.2, 2], cornerRadius: 0.3, green)
                model.addBox(from: [x, 0.2, 0.2], to: [x + 1.8, 1.8, 2], cornerRadius: 0.3, green)
            }
        case .multiplier:
            let purple = SceneColor(160, 90, 230)
            for angle in [Float.pi / 4, -Float.pi / 4] {
                let bar = model.addModel(.generateBox(size: [1.3, 6, 1.3]), purple)
                bar.orientation = simd_quatf(angle: angle, axis: [0, 0, 1])
            }
        case .jetpack:
            for x in [-1.3, 1.3] as [Float] {
                model.addModel(
                    .generateCylinder(height: 4, radius: 1.1), SceneColor(170, 176, 186), at: [x, 0, 0])
                model.addModel(
                    .generateCone(height: 1.4, radius: 1.1), SceneColor(235, 110, 40), at: [x, 2.7, 0])
            }
        case .mystery:
            model.addBox(from: [-2.3, -2.3, -2.3], to: [2.3, 2.3, 2.3], cornerRadius: 0.4, SceneColor(60, 150, 230))
            for (low, high) in [
                (SIMD3<Float>(-0.5, -2.35, -2.35), SIMD3<Float>(0.5, 2.35, 2.35)),
                (SIMD3<Float>(-2.35, -2.35, -0.5), SIMD3<Float>(2.35, 2.35, 0.5)),
            ] {
                model.addBox(from: low, to: high, SceneColor(255, 214, 80))
            }
        case .key:
            let gold = SceneColor(250, 190, 50)
            model.addBox(from: [-0.4, -2.8, -0.4], to: [0.4, 1, 0.4], gold)
            model.addBox(from: [0.4, -2.6, -0.4], to: [1.6, -1.9, 0.4], gold)
            model.addBox(from: [0.4, -1.4, -0.4], to: [1.3, -0.7, 0.4], gold)
            model.addModel(.generateSphere(radius: 1.5), gold, at: [0, 1.9, 0])
        default:
            model.addModel(
                .generateCylinder(height: 6, radius: 0.5), SceneColor(80, 220, 190))
            model.addBox(from: [-1.8, 2.2, -0.4], to: [1.8, 2.9, 0.4], SceneColor(80, 220, 190))
        }
    }

    private static func addBuilding(_ style: Int, to model: Entity) {
        let walls = [
            SceneColor(180, 154, 126), SceneColor(126, 150, 158), SceneColor(190, 176, 160),
        ]
        addBlock(to: model, walls[style % walls.count])
        for row in 0..<4 {
            let low = 0.16 + Float(row) * 0.21
            model.addBox(
                from: [-0.505, low, -0.94],
                to: [0.505, low + 0.1, -0.06],
                SceneColor(70, 86, 100)
            )
        }
    }
}
