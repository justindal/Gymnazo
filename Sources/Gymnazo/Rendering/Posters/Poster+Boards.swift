#if canImport(SwiftUI) && canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    extension Poster {
        // MARK: FrozenLake

        static func frozenLakeSize(rows: Int, cols: Int) -> CGSize {
            CGSize(width: cols * 100, height: rows * 100)
        }

        static func draw(frozenLake snapshot: FrozenLakeRenderSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            func center(_ row: Int, _ col: Int) -> CGPoint {
                CGPoint(x: CGFloat(col) * 100 + 50, y: CGFloat(row) * 100 + 50)
            }
            let crack = FrameColor(hex: 0xA9D3E6)

            canvas.background(FrameColor(hex: 0xE9F6FB))
            for col in 1..<max(snapshot.cols, 2) {
                let x = CGFloat(col) * 100
                canvas.line(
                    from: CGPoint(x: x, y: 0), to: CGPoint(x: x, y: size.height), crack, width: 3)
            }
            for row in 1..<max(snapshot.rows, 2) {
                let y = CGFloat(row) * 100
                canvas.line(
                    from: CGPoint(x: 0, y: y), to: CGPoint(x: size.width, y: y), crack, width: 3)
            }
            for row in 0..<snapshot.rows {
                for col in 0..<snapshot.cols {
                    let cell = center(row, col)
                    switch snapshot.tiles[row][col] {
                    case "S":
                        canvas.fill(ellipse: cell.offset(0, 30), 32, 12, crack.opacity(0.8))
                    case "H":
                        canvas.fill(ellipse: cell.offset(0, 2), 36, 28, FrameColor(hex: 0x1F5E82))
                        canvas.fill(ellipse: cell.offset(0, 8), 28, 19, FrameColor(hex: 0x184C6A))
                    case "G":
                        drawGift(at: cell, on: canvas)
                    default:
                        break
                    }
                }
            }

            let player = center(
                snapshot.playerIndex / snapshot.cols, snapshot.playerIndex % snapshot.cols)
            let facing: FrameCanvas.Facing =
                switch snapshot.lastAction {
                case 0: .left
                case 2: .right
                case 3: .up
                default: .down
                }
            let hat = FrameColor(hex: 0x2F7040)
            if snapshot.tile(at: snapshot.playerIndex) == "H" {
                // Sunk to the shoulders.
                canvas.clipped(
                    to: CGRect(x: player.x - 50, y: player.y - 50, width: 100, height: 62)
                ) {
                    canvas.person(
                        at: player.offset(0, 18), height: 78, shirt: red, hat: hat, facing: facing)
                }
            } else {
                let aside: CGFloat = snapshot.tile(at: snapshot.playerIndex) == "G" ? -22 : 0
                canvas.person(
                    at: player.offset(aside, -2), height: 78, shirt: red, hat: hat, facing: facing)
            }
        }

        private static func drawGift(at center: CGPoint, on canvas: FrameCanvas) {
            canvas.fill(
                roundedRect: CGRect(x: center.x - 26, y: center.y - 12, width: 52, height: 40),
                radius: 5, FrameColor(hex: 0xD9902F))
            canvas.fill(
                roundedRect: CGRect(x: center.x - 30, y: center.y - 20, width: 60, height: 15),
                radius: 4, FrameColor(hex: 0xE9A23B))
            canvas.fill(CGRect(x: center.x - 5, y: center.y - 20, width: 10, height: 48), red)
            for x: CGFloat in [-8, 8] {
                canvas.fill(ellipse: center.offset(x, -25), 9, 6, red)
            }
        }

        // MARK: CliffWalking

        static func draw(cliffWalking snapshot: CliffWalkingRenderSnapshot, on canvas: FrameCanvas)
        {
            func center(_ row: Int, _ col: Int) -> CGPoint {
                CGPoint(x: 45 + CGFloat(col) * 50, y: 45 + CGFloat(row) * 50)
            }
            let grass = [FrameColor(hex: 0x6F9C58), FrameColor(hex: 0x66924F)]

            canvas.background(FrameColor(hex: 0xE8A27C))
            canvas.fill(
                roundedRect: CGRect(x: 14, y: 14, width: 612, height: 212), radius: 14,
                FrameColor(hex: 0x4F7540))
            canvas.fill(
                polygon: [
                    CGPoint(x: 70, y: 170), CGPoint(x: 570, y: 170), CGPoint(x: 570, y: 226),
                    CGPoint(x: 70, y: 226),
                ],
                from: FrameColor(hex: 0x8C4A34), to: FrameColor(hex: 0x3F1D14)
            )
            for row in 0..<4 {
                for col in 0..<12 where row < 3 || col == 0 || col == 11 {
                    let cell = center(row, col)
                    canvas.fill(
                        CGRect(x: cell.x - 25, y: cell.y - 25, width: 50, height: 50),
                        grass[(row + col) % 2])
                }
            }
            // The broken edge of the grass above the drop.
            for col in 1...10 {
                let left = center(3, col).offset(-25, -25)
                let tooth: CGFloat = col.isMultiple(of: 2) ? 13 : 8
                canvas.fill(
                    polygon: [
                        left, left.offset(50, 0), left.offset(38, 6), left.offset(24, tooth),
                        left.offset(11, 5),
                    ],
                    grass[(col + 1) % 2])
            }
            canvas.fill(
                ellipse: center(3, 0).offset(0, 15), 17, 6, FrameColor(white: 1, alpha: 0.35))
            canvas.flag(at: center(3, 11).offset(-8, 18), height: 36)

            let facing: FrameCanvas.Facing =
                switch snapshot.lastAction {
                case 0: .up
                case 1: .right
                case 3: .left
                default: .down
                }
            canvas.person(
                at: center(snapshot.playerRow, snapshot.playerCol), height: 40, shirt: red,
                facing: facing)
        }

        // MARK: Taxi

        private static let taxiStops: [(row: Int, col: Int, name: String, color: FrameColor)] = [
            (0, 0, "R", red), (0, 4, "G", FrameColor(hex: 0x3F9152)),
            (4, 0, "Y", FrameColor(hex: 0xE0A81E)), (4, 3, "B", FrameColor(hex: 0x2F7FC1)),
        ]

        static func draw(taxi snapshot: TaxiRenderSnapshot, on canvas: FrameCanvas) {
            let cell: CGFloat = 60
            func origin(_ row: Int, _ col: Int) -> CGPoint {
                CGPoint(x: 20 + CGFloat(col) * cell, y: 30 + CGFloat(row) * cell)
            }
            func center(_ row: Int, _ col: Int) -> CGPoint {
                origin(row, col).offset(cell / 2, cell / 2)
            }
            let cream = FrameColor(hex: 0xF5E9C8)

            canvas.background(FrameColor(hex: 0xF5CF4B))
            canvas.fill(
                roundedRect: CGRect(x: 12, y: 22, width: 316, height: 316), radius: 18,
                FrameColor(hex: 0x3B3F4A))
            for line in 1..<5 {
                for dash in 0..<10 {
                    let along = CGFloat(dash) * 30 + 9
                    let across = CGFloat(line) * cell
                    canvas.line(
                        from: origin(0, 0).offset(along, across),
                        to: origin(0, 0).offset(along + 12, across), cream.opacity(0.35), width: 2)
                    canvas.line(
                        from: origin(0, 0).offset(across, along),
                        to: origin(0, 0).offset(across, along + 12), cream.opacity(0.35), width: 2)
                }
            }
            for stop in taxiStops {
                let corner = origin(stop.row, stop.col)
                canvas.fill(
                    roundedRect: CGRect(x: corner.x + 3, y: corner.y + 3, width: 54, height: 54),
                    radius: 10, stop.color)
                canvas.text(
                    stop.name, centeredAt: corner.offset(14, 15), size: 15, .white, bold: true)
            }
            for (row, col) in [(0, 1), (3, 0), (3, 2)] {
                // Each wall stands on the right of these cells and is two cells tall.
                let x = origin(row, col + 1).x
                let top = origin(row, col).y
                canvas.line(
                    from: CGPoint(x: x, y: top + 4), to: CGPoint(x: x, y: top + cell * 2 - 4),
                    cream,
                    width: 7, cap: .round)
            }

            if taxiStops.indices.contains(snapshot.destIdx) {
                let stop = taxiStops[snapshot.destIdx]
                canvas.flag(at: center(stop.row, stop.col).offset(6, 23), height: 40, .white)
            }
            if taxiStops.indices.contains(snapshot.passIdx) {
                let stop = taxiStops[snapshot.passIdx]
                canvas.person(
                    at: center(stop.row, stop.col).offset(-10, 10), height: 36,
                    shirt: FrameColor(hex: 0x5A3E6B))
            }
            drawTaxi(
                at: center(snapshot.taxiRow, snapshot.taxiCol), carrying: snapshot.passIdx == 4,
                mirrored: snapshot.taxiOrientation == 3, on: canvas)
        }

        private static func drawTaxi(
            at center: CGPoint, carrying: Bool, mirrored: Bool, on canvas: FrameCanvas
        ) {
            canvas.context.saveGState()
            canvas.context.translateBy(x: center.x, y: center.y + 4)
            canvas.context.scaleBy(x: mirrored ? -1 : 1, y: 1)
            let yellow = FrameColor(hex: 0xF5CF4B)
            canvas.fill(
                roundedRect: CGRect(x: -5, y: -25, width: 10, height: 6), radius: 1.5,
                carrying ? FrameColor(hex: 0x7FB069) : .white)
            canvas.fill(
                polygon: [
                    CGPoint(x: -17, y: -4), CGPoint(x: -10, y: -19), CGPoint(x: 9, y: -19),
                    CGPoint(x: 18, y: -4),
                ],
                yellow)
            canvas.fill(
                polygon: [
                    CGPoint(x: -12, y: -4), CGPoint(x: -7.5, y: -15), CGPoint(x: -1.5, y: -15),
                    CGPoint(x: -1.5, y: -4),
                ],
                FrameColor(hex: 0xBFE3F2))
            canvas.fill(
                polygon: [
                    CGPoint(x: 1.5, y: -4), CGPoint(x: 1.5, y: -15), CGPoint(x: 7, y: -15),
                    CGPoint(x: 13, y: -4),
                ],
                FrameColor(hex: 0xBFE3F2))
            if carrying {
                canvas.fill(circle: CGPoint(x: -5.5, y: -8), radius: 4, skin)
            }
            canvas.fill(
                roundedRect: CGRect(x: -26, y: -5, width: 52, height: 15), radius: 5, yellow)
            for index in 0..<8 {
                canvas.fill(CGRect(x: -23 + CGFloat(index) * 6, y: 0, width: 3, height: 3), ink)
            }
            for x: CGFloat in [-14, 14] {
                canvas.fill(circle: CGPoint(x: x, y: 11), radius: 6.5, FrameColor(hex: 0x14151B))
                canvas.fill(circle: CGPoint(x: x, y: 11), radius: 2.6, FrameColor(hex: 0xC9CBD6))
            }
            canvas.context.restoreGState()
        }

        // MARK: Blackjack

        static func draw(blackjack snapshot: BlackjackRenderSnapshot, on canvas: FrameCanvas) {
            let middle = canvas.size.width / 2
            canvas.background(FrameColor(hex: 0x1C6146))
            canvas.fill(ellipse: CGPoint(x: middle, y: 0), 420, 236, FrameColor(hex: 0x226E51))

            canvas.text(
                "Dealer \(snapshot.dealerCard)", centeredAt: CGPoint(x: middle, y: 38), size: 24,
                .white, bold: true)
            drawCard(
                at: CGPoint(x: middle - 100, y: 62), value: snapshot.dealerCardValueStr,
                suit: snapshot.dealerCardSuit, on: canvas)
            drawCardBack(at: CGPoint(x: middle + 10, y: 62), on: canvas)

            canvas.text(
                "Player \(snapshot.playerSum)", centeredAt: CGPoint(x: middle, y: 282), size: 24,
                .white, bold: true)
            let count = snapshot.playerCardValueStrs.count
            let step = count > 1 ? min(110, (540 - cardSize.width) / CGFloat(count - 1)) : 0
            let left = middle - (step * CGFloat(max(0, count - 1)) + cardSize.width) / 2
            for index in 0..<count {
                drawCard(
                    at: CGPoint(x: left + step * CGFloat(index), y: 306),
                    value: snapshot.playerCardValueStrs[index],
                    suit: index < snapshot.playerCardSuits.count
                        ? snapshot.playerCardSuits[index] : "",
                    on: canvas)
            }
            if snapshot.usableAce {
                canvas.text(
                    "Usable ace", centeredAt: CGPoint(x: middle, y: 466), size: 16,
                    FrameColor(white: 1, alpha: 0.8))
            }
        }

        private static let cardSize = CGSize(width: 90, height: 128)

        private static func drawCardShape(
            at origin: CGPoint, _ color: FrameColor, on canvas: FrameCanvas
        ) {
            canvas.fill(
                roundedRect: CGRect(origin: origin.offset(5, 6), size: cardSize), radius: 11,
                FrameColor(hex: 0x14132B, alpha: 0.25))
            let card = CGRect(origin: origin, size: cardSize)
            canvas.fill(roundedRect: card, radius: 11, color)
            canvas.stroke(roundedRect: card, radius: 11, ink.opacity(0.2), width: 1.5)
        }

        private static func drawCardBack(at origin: CGPoint, on canvas: FrameCanvas) {
            drawCardShape(at: origin, FrameColor(hex: 0x24559F), on: canvas)
            canvas.stroke(
                roundedRect: CGRect(origin: origin, size: cardSize).insetBy(dx: 8, dy: 8),
                radius: 6,
                FrameColor(white: 1, alpha: 0.5), width: 2.5)
        }

        private static func drawCard(
            at origin: CGPoint, value: String, suit: String, on canvas: FrameCanvas
        ) {
            drawCardShape(at: origin, .white, on: canvas)
            let color = suit == "H" || suit == "D" ? FrameColor(hex: 0xC92F22) : ink
            let symbol = ["H": "♥", "D": "♦", "C": "♣", "S": "♠"][suit] ?? ""
            canvas.text(value, centeredAt: origin.offset(22, 24), size: 28, color, bold: true)
            canvas.text(
                symbol, centeredAt: origin.offset(cardSize.width / 2, 78), size: 52, color)
        }

        // MARK: KeyDoor

        static func draw(keyDoor snapshot: KeyDoorSnapshot, on canvas: FrameCanvas) {
            let cellSize = KeyDoorRenderer.cellSize
            let margin = KeyDoorRenderer.margin
            func rect(_ cell: KeyDoorCell) -> CGRect {
                CGRect(
                    x: margin + CGFloat(cell.column) * cellSize,
                    y: margin + CGFloat(cell.row) * cellSize, width: cellSize, height: cellSize)
            }
            func center(_ cell: KeyDoorCell) -> CGPoint {
                CGPoint(x: rect(cell).midX, y: rect(cell).midY)
            }

            canvas.background(FrameColor(hex: 0x3E2A4C))
            for row in 0..<snapshot.size {
                for column in 0..<snapshot.size {
                    let cell = KeyDoorCell(row: row, column: column)
                    if snapshot.isWall(cell) {
                        canvas.fill(rect(cell), FrameColor(hex: 0x3E2A4C))
                        canvas.fill(
                            roundedRect: rect(cell).insetBy(dx: 3, dy: 3), radius: 7,
                            FrameColor(hex: 0x543A66))
                    } else {
                        canvas.fill(
                            rect(cell),
                            FrameColor(hex: (row + column).isMultiple(of: 2) ? 0x9B7FAE : 0x9277A5))
                    }
                }
            }

            canvas.flag(at: center(snapshot.goal).offset(-8, 18), height: 36)
            drawDoor(in: rect(snapshot.door), isOpen: snapshot.hasKey, on: canvas)
            if !snapshot.hasKey {
                drawKey(at: center(snapshot.key), scale: 1, on: canvas)
            }
            let player = center(snapshot.player)
            canvas.person(at: player, height: 42, shirt: red)
            if snapshot.hasKey {
                drawKey(at: player.offset(15, 4), scale: 0.6, on: canvas)
            }
        }

        private static func drawDoor(in rect: CGRect, isOpen: Bool, on canvas: FrameCanvas) {
            let frame = FrameColor(hex: 0x3A2408)
            let wood = FrameColor(hex: 0xC98238)
            guard !isOpen else {
                canvas.fill(rect, FrameColor(hex: 0x9277A5))
                canvas.fill(
                    roundedRect: CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: 9),
                    radius: 3, wood)
                return
            }
            canvas.fill(roundedRect: rect, radius: 6, frame)
            canvas.fill(roundedRect: rect.insetBy(dx: 5, dy: 5), radius: 4, wood)
            canvas.fill(circle: CGPoint(x: rect.midX, y: rect.midY - 3), radius: 5, frame)
            canvas.fill(
                polygon: [
                    CGPoint(x: rect.midX - 2.5, y: rect.midY - 2),
                    CGPoint(x: rect.midX + 2.5, y: rect.midY - 2),
                    CGPoint(x: rect.midX + 5, y: rect.midY + 11),
                    CGPoint(x: rect.midX - 5, y: rect.midY + 11),
                ],
                frame)
        }

        private static func drawKey(at center: CGPoint, scale: CGFloat, on canvas: FrameCanvas) {
            canvas.stroke(
                circle: center.offset(0, -10 * scale), radius: 7.5 * scale, yellow,
                width: 5.5 * scale)
            canvas.line(
                from: center.offset(0, -2 * scale), to: center.offset(0, 18 * scale), yellow,
                width: 5.5 * scale, cap: .round)
            for y: CGFloat in [10, 17] {
                canvas.line(
                    from: center.offset(0, y * scale), to: center.offset(8 * scale, y * scale),
                    yellow,
                    width: 5 * scale, cap: .round)
            }
        }
    }
#endif
