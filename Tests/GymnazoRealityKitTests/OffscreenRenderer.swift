import CoreGraphics
import Metal
import RealityKit

@testable import GymnazoRealityKit

/// Draws a stage into memory, without a window.
@MainActor
final class OffscreenRenderer {
    struct SetupFailed: Error {}

    private let width: Int
    private let height: Int
    private let renderer: RealityRenderer
    private let texture: any MTLTexture
    private let finished: any MTLSharedEvent
    private var frame: UInt64 = 0

    init(root: Entity, camera: Entity, width: Int = 300, height: Int = 200) throws {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb, width: width, height: height, mipmapped: false)
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .shared
        guard let device = MTLCreateSystemDefaultDevice(),
            let texture = device.makeTexture(descriptor: descriptor),
            let finished = device.makeSharedEvent()
        else { throw SetupFailed() }
        self.width = width
        self.height = height
        self.texture = texture
        self.finished = finished
        renderer = try RealityRenderer()
        renderer.entities.append(root)
        renderer.activeCamera = camera
        renderer.lighting.resource = .outdoors
    }

    /// Returns the frame's RGBA bytes, row by row.
    func draw() throws -> [UInt8] {
        frame += 1
        try renderer.updateAndRender(
            deltaTime: 0,
            cameraOutput: .init(.singleProjection(colorTexture: texture)),
            actionsAfterRender: [.signal(finished, value: frame)]
        )
        guard finished.wait(untilSignaledValue: frame, timeoutMS: 10_000) else { throw SetupFailed() }
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        texture.getBytes(
            &pixels,
            bytesPerRow: width * 4,
            from: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0
        )
        return pixels
    }
}
