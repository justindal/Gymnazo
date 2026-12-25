import MetalKit
import RealityKit
import SwiftUI

/// The entities that show one environment, kept up to date with its snapshots.
@MainActor
protocol Stage: AnyObject, Sendable {
    associatedtype Snapshot

    init()

    /// Holds everything in the scene, including its lights and camera.
    var root: Entity { get }
    var camera: PerspectiveCamera { get }
    func show(_ snapshot: Snapshot)
}

/// A live view of a ``Stage``.
///
/// It draws only when it has a new snapshot. `RealityView` draws all the time, which slows
/// training on the same GPU.
struct StageView<Content: Stage> {
    let snapshot: Content.Snapshot

    @MainActor
    func makeCoordinator() -> StageRenderer<Content> {
        StageRenderer()
    }

    @MainActor
    private func makeView(_ renderer: StageRenderer<Content>) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        renderer.attach(to: view)
        renderer.show(snapshot, in: view)
        return view
    }
}

#if os(macOS)
    extension StageView: NSViewRepresentable {
        func makeNSView(context: Context) -> MTKView { makeView(context.coordinator) }

        func updateNSView(_ view: MTKView, context: Context) {
            context.coordinator.show(snapshot, in: view)
        }
    }
#else
    extension StageView: UIViewRepresentable {
        func makeUIView(context: Context) -> MTKView { makeView(context.coordinator) }

        func updateUIView(_ view: MTKView, context: Context) {
            context.coordinator.show(snapshot, in: view)
        }
    }
#endif
