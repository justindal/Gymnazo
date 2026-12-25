import Gymnazo
import SwiftUI

/// A live 3D view of CarRacing, from a camera that follows the car.
///
/// Pass it a new snapshot after every step, from `render()` in the `human` render mode or from
/// `CarRacing.currentSnapshot`. It is for people to watch: the agent's observation is still the
/// 2D image from above, which also has the speed, wheel and steering indicators.
public struct CarRacing3DView: View {
    private let snapshot: CarRacingSnapshot

    /// Creates a view of `snapshot`.
    public init(snapshot: CarRacingSnapshot) {
        self.snapshot = snapshot
    }

    public var body: some View {
        StageView<CarRacingStage>(snapshot: snapshot)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("CarRacing environment")
            .accessibilityValue("Speed \(Int(snapshot.trueSpeed))")
    }
}
