import Foundation
import Gymnazo
import RealityKit

/// A ``CarRacingSnapshot`` seen by a camera that follows the car.
@MainActor
final class CarRacingStage: Stage {
    /// Everything about a snapshot that stays the same during an episode.
    private struct Track: Equatable {
        struct Tile: Equatable {
            let xs: [Float]
            let ys: [Float]
            let color: SceneColor
        }

        let tiles: [Tile]
        let ground: SceneColor
        let grass: SceneColor

        init(_ snapshot: CarRacingSnapshot) {
            tiles = zip(snapshot.roadPoly, snapshot.roadColors).map { polygon, color in
                Tile(xs: polygon.0, ys: polygon.1, color: SceneColor(color.0, color.1, color.2))
            }
            let (background, patches) = (snapshot.bgColor, snapshot.grassColor)
            ground = SceneColor(background.0, background.1, background.2)
            grass = SceneColor(patches.0, patches.1, patches.2)
        }
    }

    let root = Entity()
    let camera = PerspectiveCamera()

    /// Turns the track's z-up coordinates into RealityKit's y-up ones.
    private let world = Entity()
    /// Moves with the car, without turning, to keep the sky and the shadows around it.
    private let surroundings = Entity()
    private let car = CarRacingCar()
    private var scenery = Entity()
    private var track: Track?

    /// How often the scenery was built.
    private(set) var trackCount = 0

    init() {
        surroundings.addSky(SceneColor(163, 205, 228), radius: 1_500)
        surroundings.addSun(from: [12, 20, 9], shadowDistance: 80)
        root.addChild(surroundings)
        camera.camera.fieldOfViewInDegrees = 55
        camera.camera.near = 0.2
        camera.camera.far = 3_000
        root.addChild(camera)
        world.orientation = simd_quatf(angle: -.pi / 2, axis: [1, 0, 0])
        world.addChild(car.root)
        root.addChild(world)
    }

    func show(_ snapshot: CarRacingSnapshot) {
        let track = Track(snapshot)
        if track != self.track {
            scenery.removeFromParent()
            scenery = Self.scenery(for: track)
            world.addChild(scenery)
            self.track = track
            trackCount += 1
        }
        car.show(snapshot)

        let position = SIMD3(snapshot.carX, 0, -snapshot.carY)
        let forward = SIMD3(-sin(snapshot.carAngle), 0, -cos(snapshot.carAngle))
        surroundings.position = position
        camera.look(
            at: position + forward * 9,
            from: position - forward * 11 + [0, 6.5, 0],
            relativeTo: nil
        )
    }

    private static func scenery(for track: Track) -> Entity {
        let scenery = Entity()
        func add(_ polygons: [[SIMD3<Float>]], height: Float = 0, _ color: SceneColor) {
            guard let mesh = MeshResource.polygons(polygons, height: height) else { return }
            scenery.addModel(mesh, color)
        }

        let edge: Float = 3_000
        add([[[-edge, -edge, -0.1], [edge, -edge, -0.1], [edge, edge, -0.1], [-edge, edge, -0.1]]], track.ground)

        let size = TrackConstants.grassDim
        var patches: [[SIMD3<Float>]] = []
        for column in stride(from: -20, through: 20, by: 2) {
            for row in stride(from: -20, through: 20, by: 2) {
                let (x, y) = (Float(column) * size, Float(row) * size)
                patches.append([
                    [x, y, -0.05], [x + size, y, -0.05],
                    [x + size, y + size, -0.05], [x, y + size, -0.05],
                ])
            }
        }
        add(patches, track.grass)

        // Later tiles go on top, as in the 2D drawing. The step keeps overlaps from flickering, and
        // the tiles' sides keep the grass from showing through it.
        let thickness: Float = 0.04
        var tiles: [SceneColor: [[SIMD3<Float>]]] = [:]
        for (index, tile) in track.tiles.enumerated() {
            tiles[tile.color, default: []].append(
                zip(tile.xs, tile.ys).map { SIMD3($0, $1, Float(index) * 1e-4 - thickness) })
        }
        for (color, polygons) in tiles { add(polygons, height: thickness, color) }
        return scenery
    }
}

/// The car, with its wheels steering and turning, in the track's z-up coordinates.
@MainActor
private final class CarRacingCar {
    let root = Entity()

    private let hull = Entity()
    /// Each wheel's steering and, inside it, its rolling.
    private var wheels: [(steering: Entity, rolling: Entity)] = []

    init() {
        let red = SceneColor(235, 50, 40)
        addHull(CarConstants.hullPoly1, from: 0.2, height: 0.15, red)
        addHull(CarConstants.hullPoly2, from: 0.25, height: 0.4, red)
        addHull(CarConstants.hullPoly3, from: 0.2, height: 0.75, red)
        addHull(CarConstants.hullPoly4, from: 1.15, height: 0.12, red)
        for x in [-0.8, 0.7] as [Float] {
            hull.addBox(from: [x, -2.3, 0.5], to: [x + 0.1, -1.9, 1.15], SceneColor(40, 40, 46))
        }
        hull.addModel(.generateSphere(radius: 0.32), SceneColor(245, 245, 245), at: [0, -0.35, 1.1])
        root.addChild(hull)

        let radius = CarConstants.wheelR * CarConstants.size
        let width = 2 * CarConstants.wheelW * CarConstants.size
        let tire = MeshResource.generateCylinder(height: width, radius: radius)
        for _ in CarConstants.wheelPositions {
            let steering = Entity()
            let rolling = Entity()
            let wheel = rolling.addModel(tire, SceneColor(28, 28, 32))
            wheel.orientation = simd_quatf(angle: .pi / 2, axis: [0, 0, 1])
            let half = width / 2 + 0.01
            rolling.addBox(
                from: [-half, -radius * 0.7, -0.07],
                to: [half, radius * 0.7, 0.07],
                SceneColor(190, 190, 196)
            )
            rolling.position.z = radius
            steering.addChild(rolling)
            root.addChild(steering)
            wheels.append((steering, rolling))
        }
    }

    private func addHull(
        _ polygon: [(Float, Float)],
        from bottom: Float,
        height: Float,
        _ color: SceneColor
    ) {
        let scale = CarConstants.size
        let corners = polygon.map { SIMD3($0.0 * scale, $0.1 * scale, bottom) }
        guard let mesh = MeshResource.polygons([corners], height: height) else { return }
        hull.addModel(mesh, color)
    }

    func show(_ snapshot: CarRacingSnapshot) {
        hull.position = [snapshot.carX, snapshot.carY, 0]
        hull.orientation = simd_quatf(angle: snapshot.carAngle, axis: [0, 0, 1])
        for (wheel, state) in zip(wheels, snapshot.wheelPositions) {
            wheel.steering.position = [state.x, state.y, 0]
            wheel.steering.orientation = simd_quatf(angle: state.angle, axis: [0, 0, 1])
            wheel.rolling.orientation = simd_quatf(angle: -state.phase, axis: [1, 0, 0])
        }
    }
}
