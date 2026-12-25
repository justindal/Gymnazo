import CoreGraphics
import Foundation
import Gymnazo
import Metal
import RealityKit
import SwiftUI

/// A ``MuJoCoScene`` as RealityKit entities, with lights and a camera.
@MainActor
final class MuJoCoStage {
    let root = Entity()
    let camera = PerspectiveCamera()

    /// Turns MuJoCo's z-up coordinates into RealityKit's y-up ones.
    private let world = Entity()
    private var models: [ModelEntity] = []
    private var scene: MuJoCoScene?

    init() {
        world.orientation = simd_quatf(angle: -.pi / 2, axis: [1, 0, 0])
        root.addChild(world)

        // A main light from above and a weak one from below, so no side is black.
        for (intensity, position) in [
            (3_000, [1, 3, 2]), (800, [-1, -2, 2]),
        ] as [(Float, SIMD3<Float>)] {
            let light = DirectionalLight()
            light.light.intensity = intensity
            light.look(at: .zero, from: position, relativeTo: nil)
            root.addChild(light)
        }

        camera.camera.fieldOfViewInDegrees = 45
        camera.look(at: [0, 0.2, 0], from: [0, 0.6, 2.1], relativeTo: nil)
        root.addChild(camera)
    }

    func show(_ scene: MuJoCoScene) throws {
        guard scene != self.scene else { return }
        if !hasSameShapes(as: scene) {
            models.forEach { $0.removeFromParent() }
            models = try scene.capsules.map { capsule in
                let color = capsule.color
                let material = SimpleMaterial(
                    color: .init(
                        red: CGFloat(color.x),
                        green: CGFloat(color.y),
                        blue: CGFloat(color.z),
                        alpha: CGFloat(color.w)
                    ),
                    roughness: 0.5,
                    isMetallic: false
                )
                return ModelEntity(
                    mesh: try .capsule(radius: capsule.radius, halfLength: capsule.halfLength),
                    materials: [material]
                )
            }
            models.forEach { world.addChild($0) }
        }
        for (model, capsule) in zip(models, scene.capsules) {
            model.position = capsule.center
            model.orientation = simd_quatf(from: [0, 0, 1], to: capsule.axis)
        }
        self.scene = scene
    }

    private func hasSameShapes(as other: MuJoCoScene) -> Bool {
        guard let scene, scene.capsules.count == other.capsules.count else { return false }
        return zip(scene.capsules, other.capsules).allSatisfy {
            $0.radius == $1.radius && $0.halfLength == $1.halfLength && $0.color == $1.color
        }
    }
}

extension MeshResource {
    /// A capsule along the z axis, which RealityKit has no generator for.
    @MainActor
    static func capsule(radius: Float, halfLength: Float) throws -> MeshResource {
        let segments = 32
        let rings = 8
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var indices: [UInt32] = []

        // Rings from the bottom to the top. The equator appears twice, once for each end.
        for (center, latitudes) in [(-halfLength, -rings...0), (halfLength, 0...rings)] {
            for latitude in latitudes {
                let elevation = Float(latitude) / Float(rings) * .pi / 2
                for segment in 0...segments {
                    let angle = Float(segment) / Float(segments) * 2 * .pi
                    let normal = SIMD3(
                        cos(elevation) * cos(angle), cos(elevation) * sin(angle), sin(elevation))
                    normals.append(normal)
                    positions.append(normal * radius + [0, 0, center])
                }
            }
        }
        let row = UInt32(segments + 1)
        for ring in 0..<UInt32(2 * rings + 1) {
            for segment in 0..<UInt32(segments) {
                let corner = ring * row + segment
                indices += [corner, corner + 1, corner + row + 1]
                indices += [corner, corner + row + 1, corner + row]
            }
        }

        var descriptor = MeshDescriptor(name: "capsule")
        descriptor.positions = MeshBuffer(positions)
        descriptor.normals = MeshBuffer(normals)
        descriptor.primitives = .triangles(indices)
        return try .generate(from: [descriptor])
    }
}

/// Draws scenes into images, without a window.
@MainActor
final class MuJoCoFrameRenderer {
    nonisolated static let width = 600
    nonisolated static let height = 400

    private static var shared: MuJoCoFrameRenderer?

    let renderer: RealityRenderer
    private let stage = MuJoCoStage()
    private let texture: any MTLTexture
    private let finished: any MTLSharedEvent
    private var frame: UInt64 = 0

    init() throws {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb,
            width: Self.width,
            height: Self.height,
            mipmapped: false
        )
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .shared
        guard let device = MTLCreateSystemDefaultDevice(),
            let texture = device.makeTexture(descriptor: descriptor),
            let finished = device.makeSharedEvent()
        else {
            throw GymnazoError.operationFailed("Metal could not create a render target.")
        }
        self.texture = texture
        self.finished = finished
        renderer = try RealityRenderer()
        renderer.entities.append(stage.root)
        renderer.activeCamera = stage.camera
        renderer.cameraSettings.colorBackground = .color(
            CGColor(srgbRed: 0.92, green: 0.95, blue: 0.98, alpha: 1))
    }

    /// Draws a scene on the main thread, waiting for it when called from another one.
    nonisolated static func image(of scene: MuJoCoScene) throws -> CGImage {
        func draw() throws -> CGImage {
            try MainActor.assumeIsolated {
                let renderer = try shared ?? MuJoCoFrameRenderer()
                shared = renderer
                return try renderer.image(of: scene)
            }
        }
        return try Thread.isMainThread ? draw() : DispatchQueue.main.sync(execute: draw)
    }

    func image(of scene: MuJoCoScene) throws -> CGImage {
        try stage.show(scene)
        frame += 1
        try renderer.updateAndRender(
            deltaTime: 0,
            cameraOutput: .init(.singleProjection(colorTexture: texture)),
            actionsAfterRender: [.signal(finished, value: frame)]
        )
        guard finished.wait(untilSignaledValue: frame, timeoutMS: 5_000) else {
            throw GymnazoError.operationFailed("RealityKit did not finish a frame in time.")
        }
        return try readTexture()
    }

    private func readTexture() throws -> CGImage {
        let bytesPerRow = Self.width * 4
        var pixels = Data(count: bytesPerRow * Self.height)
        pixels.withUnsafeMutableBytes { buffer in
            texture.getBytes(
                buffer.baseAddress!,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, Self.width, Self.height),
                mipmapLevel: 0
            )
        }
        // RealityKit writes Display P3 values, whatever the texture's format says.
        guard let colorSpace = CGColorSpace(name: CGColorSpace.displayP3),
            let provider = CGDataProvider(data: pixels as CFData),
            let image = CGImage(
                width: Self.width,
                height: Self.height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            )
        else {
            throw GymnazoError.operationFailed("InvertedPendulum could not create a render frame.")
        }
        return image
    }
}

/// A live 3D view of a ``MuJoCoScene``.
public struct MuJoCoView: View {
    private let scene: MuJoCoScene
    @State private var stage = MuJoCoStage()

    /// Creates a view that shows one frame. Pass it a new scene after every step.
    public init(scene: MuJoCoScene) {
        self.scene = scene
    }

    public var body: some View {
        RealityView { content in
            content.camera = .virtual
            content.add(stage.root)
        } update: { _ in
            try? stage.show(scene)
        }
        .accessibilityLabel("MuJoCo environment")
    }
}
