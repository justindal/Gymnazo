#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI view that draws a MountainCar snapshot.
    public struct MountainCarView: View {
        let snapshot: MountainCarSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: MountainCarSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.wide) { canvas in
                Poster.draw(mountainCar: snapshot, on: canvas)
            }
            .accessibilityLabel("MountainCar environment")
        }
    }
#endif
