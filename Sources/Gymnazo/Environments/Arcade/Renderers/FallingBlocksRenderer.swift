#if canImport(CoreGraphics)
    import CoreGraphics

    /// Draws ``FallingBlocksSnapshot`` as an image frame.
    enum FallingBlocksRenderer {
        static let cellSize: CGFloat = 30
        /// Columns beside the board that show the piece to place and the one after it.
        static let sideColumns = 6

        private static let background = FrameColor(24, 28, 40)
        private static let empty = FrameColor(40, 46, 62)

        static func frameSize(for snapshot: FallingBlocksSnapshot) -> CGSize {
            CGSize(
                width: CGFloat(snapshot.width + sideColumns + 1) * cellSize,
                height: CGFloat(max(snapshot.height, 8) + 2) * cellSize
            )
        }

        static func image(snapshot: FallingBlocksSnapshot) -> CGImage? {
            let size = frameSize(for: snapshot)
            return FrameCanvas.image(
                width: Int(size.width),
                height: Int(size.height),
                origin: .topLeft
            ) { canvas in
                draw(snapshot, on: canvas)
            }
        }

        static func draw(_ snapshot: FallingBlocksSnapshot, on canvas: FrameCanvas) {
            canvas.fill(CGRect(origin: .zero, size: canvas.size), background)
            for (index, piece) in snapshot.cells.enumerated() {
                let rect = cellRect(
                    column: CGFloat(index % snapshot.width) + 1,
                    row: CGFloat(index / snapshot.width) + 1)
                canvas.fill(rect, piece.map(color) ?? empty)
            }

            let side = CGFloat(snapshot.width) + 2
            canvas.text(
                "Score \(snapshot.score)",
                centeredAt: CGPoint(x: (side + 2) * cellSize, y: 1.5 * cellSize), size: 16, .white,
                bold: true)
            for (piece, row) in [(snapshot.piece, 3), (snapshot.nextPiece, 6)]
                as [(FallingBlocksPiece, CGFloat)]
            {
                for cell in piece.turns[0].cells {
                    let rect = cellRect(
                        column: side + CGFloat(cell.column), row: row + CGFloat(cell.row))
                    canvas.fill(rect, color(piece))
                }
            }
        }

        private static func cellRect(column: CGFloat, row: CGFloat) -> CGRect {
            CGRect(
                x: column * cellSize, y: row * cellSize, width: cellSize, height: cellSize
            ).insetBy(dx: 1, dy: 1)
        }

        private static func color(_ piece: FallingBlocksPiece) -> FrameColor {
            switch piece {
            case .i: FrameColor(232, 86, 86)
            case .o: FrameColor(84, 150, 230)
            case .t: FrameColor(238, 200, 80)
            case .s: FrameColor(236, 140, 180)
            case .z: FrameColor(96, 190, 120)
            case .j: FrameColor(240, 150, 70)
            case .l: FrameColor(226, 222, 206)
            }
        }
    }
#endif

#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI view that draws a ``FallingBlocks`` board.
    public struct FallingBlocksView: View {
        /// The board to draw.
        public let snapshot: FallingBlocksSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: FallingBlocksSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.square) { canvas in
                Poster.draw(fallingBlocks: snapshot, on: canvas)
            }
            .accessibilityLabel(
                "Falling Blocks environment, score \(snapshot.score), \(snapshot.lines) lines cleared"
            )
        }
    }
#endif
