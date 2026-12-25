import Gymnazo
import SwiftUI

/// A live 3D view of MetroRunner, from behind the runner.
///
/// Pass it a new snapshot after every step, from `render()` in the `human` render mode or from
/// `MetroRunner.currentSnapshot`. It draws only the scene, without the distance or the score.
public struct MetroRunner3DView: View {
    private let snapshot: MetroRunnerSnapshot

    /// Creates a view of `snapshot`.
    public init(snapshot: MetroRunnerSnapshot) {
        self.snapshot = snapshot
    }

    public var body: some View {
        StageView<MetroRunnerStage>(snapshot: snapshot)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("MetroRunner environment")
            .accessibilityValue(
                "Distance \(Int(snapshot.distance)), \(snapshot.coins) coins, "
                    + (snapshot.dead ? "crashed" : "running")
            )
    }
}
