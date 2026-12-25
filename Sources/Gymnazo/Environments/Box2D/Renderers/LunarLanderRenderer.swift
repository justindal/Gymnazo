#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI view that draws a LunarLander snapshot.
    public struct LunarLanderView: View {
        let snapshot: LunarLanderSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: LunarLanderSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.wide) { canvas in
                Poster.draw(lunarLander: snapshot, on: canvas)
            }
            .accessibilityLabel("LunarLander environment")
        }
    }

    #Preview {
        let sampleSnapshot = LunarLanderSnapshot(
            x: 10, y: 10, angle: 0.1,
            leftLegX: 10.667, leftLegY: 9.4, leftLegAngle: 0.4,
            rightLegX: 9.333, rightLegY: 9.4, rightLegAngle: -0.4,
            leftLegContact: false, rightLegContact: false,
            mainEnginePower: 1.0, sideEnginePower: 0,
            terrainX: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
            terrainY: [2, 2.5, 3, 3.33, 3.33, 3.33, 3.33, 3, 2.5, 2, 2],
            helipadX1: 8, helipadX2: 12, helipadY: 3.33,
            gameOver: false
        )

        LunarLanderView(snapshot: sampleSnapshot)
            .frame(width: 600, height: 400)
    }
#endif
