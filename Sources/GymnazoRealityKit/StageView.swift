import RealityKit
import SwiftUI

/// The entities that show one environment, kept up to date with its snapshots.
@MainActor
protocol Stage: AnyObject, Sendable {
    associatedtype Snapshot

    init()

    /// Holds everything in the scene, including its lights and camera.
    var root: Entity { get }
    func show(_ snapshot: Snapshot)
}

/// A live view of a ``Stage``.
struct StageView<Content: Stage>: View {
    /// SwiftUI creates a new default value on every update, so the stage is only built when used.
    @MainActor
    private final class Storage {
        lazy var stage = Content()
    }

    let snapshot: Content.Snapshot
    @State private var storage = Storage()

    var body: some View {
        RealityView { content in
            content.camera = .virtual
            // The default surroundings are bright enough to wash out the colors.
            if let outdoors = EnvironmentResource.outdoors { content.environment = .skybox(outdoors) }
            content.add(storage.stage.root)
            storage.stage.show(snapshot)
        } update: { _ in
            storage.stage.show(snapshot)
        }
    }
}
