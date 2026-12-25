import MetalKit
import RealityKit

/// Draws a ``Stage`` into a Metal view, once for each new snapshot.
@MainActor
final class StageRenderer<Content: Stage>: NSObject, MTKViewDelegate {
    private let stage: Content
    private let renderer: RealityRenderer?
    private var snapshot: Content.Snapshot?
    private var needsFrame = false
    private var lastFrame = CACurrentMediaTime()

    init(stage: Content = Content()) {
        self.stage = stage
        renderer = try? RealityRenderer()
        super.init()
        renderer?.entities.append(stage.root)
        renderer?.activeCamera = stage.camera
        renderer?.cameraSettings.antialiasing = .multisample4X
        // The default surroundings are bright enough to wash out the colors.
        renderer?.lighting.resource = .outdoors
    }

    func attach(to view: MTKView) {
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.framebufferOnly = false
        view.preferredFramesPerSecond = 60
        view.isPaused = true
        view.delegate = self
        // RealityKit draws in Display P3.
        (view.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
    }

    /// Draws `snapshot` in the view's next frame.
    func show(_ snapshot: Content.Snapshot, in view: MTKView) {
        self.snapshot = snapshot
        requestFrame(in: view)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        requestFrame(in: view)
    }

    func draw(in view: MTKView) {
        guard needsFrame, let snapshot, let renderer else {
            view.isPaused = true
            return
        }
        // Without a drawable, the view tries again in its next frame.
        guard let drawable = view.currentDrawable,
            let output = try? RealityRenderer.CameraOutput(
                .singleProjection(colorTexture: drawable.texture))
        else { return }
        needsFrame = false
        stage.show(snapshot)

        let now = CACurrentMediaTime()
        nonisolated(unsafe) let presented = drawable
        try? renderer.updateAndRender(
            deltaTime: now - lastFrame,
            cameraOutput: output,
            whenScheduled: { _ in presented.present() }
        )
        lastFrame = now
    }

    private func requestFrame(in view: MTKView) {
        needsFrame = true
        if view.isPaused { view.isPaused = false }
    }
}
