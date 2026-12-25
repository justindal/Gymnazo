#if canImport(CoreGraphics)
    import CoreGraphics

    /// Draws ``MinesweeperSnapshot`` as an image frame.
    enum MinesweeperImageRenderer {
        static let cellSize: CGFloat = 50
        static let margin: CGFloat = 20

        static func image(snapshot: MinesweeperSnapshot) -> CGImage? {
            FrameCanvas.image(
                width: snapshot.width * Int(cellSize) + Int(margin) * 2,
                height: snapshot.height * Int(cellSize) + Int(margin) * 2,
                origin: .topLeft,
                background: FrameColor(120, 124, 132)
            ) { canvas in
                for (index, cell) in snapshot.cells.enumerated() {
                    let tile = CGRect(
                        x: margin + CGFloat(index % snapshot.width) * cellSize,
                        y: margin + CGFloat(index / snapshot.width) * cellSize,
                        width: cellSize, height: cellSize
                    ).insetBy(dx: 1, dy: 1)
                    let center = CGPoint(x: tile.midX, y: tile.midY)
                    switch cell {
                    case .closed:
                        canvas.fill(tile, FrameColor(176, 182, 192))
                    case .open(let mines):
                        canvas.fill(tile, FrameColor(236, 236, 232))
                        if mines > 0 {
                            canvas.text(
                                "\(mines)", centeredAt: center, size: 26, color(for: mines),
                                bold: true)
                        }
                    case .mine, .openedMine:
                        canvas.fill(
                            tile,
                            cell == .openedMine
                                ? FrameColor(222, 62, 50) : FrameColor(176, 182, 192))
                        canvas.fill(circle: center, radius: 12, FrameColor(28, 30, 36))
                    }
                }
            }
        }

        private static func color(for mines: Int) -> FrameColor {
            switch mines {
            case 1: FrameColor(36, 84, 210)
            case 2: FrameColor(34, 128, 58)
            case 3: FrameColor(208, 44, 40)
            case 4: FrameColor(28, 34, 118)
            case 5: FrameColor(126, 34, 34)
            case 6: FrameColor(22, 126, 130)
            case 7: FrameColor(28, 30, 36)
            default: FrameColor(104, 108, 116)
            }
        }
    }
#endif

#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI view that draws a ``Minesweeper`` board.
    public struct MinesweeperView: View {
        /// The board to draw.
        public let snapshot: MinesweeperSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: MinesweeperSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.minesweeperSize(for: snapshot)) { canvas in
                Poster.draw(minesweeper: snapshot, on: canvas)
            }
            .accessibilityLabel("Minesweeper environment, \(status)")
        }

        private var status: String {
            guard snapshot.isGameOver else {
                return "\(snapshot.safeCellsLeft) safe cells left to open"
            }
            return snapshot.isWon ? "all safe cells open" : "a mine was opened"
        }
    }
#endif
