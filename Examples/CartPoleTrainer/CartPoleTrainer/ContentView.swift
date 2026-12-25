import Charts
import SwiftUI

struct ContentView: View {
    @State private var trainer = Trainer()

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 24) {
                game
                chart
                button
            }
            .padding()
            .navigationTitle("CartPole")
        }
    }

    private var game: some View {
        ZStack {
            Color.white
            if let frame = trainer.frame {
                Image(decorative: frame, scale: 1)
                    .resizable()
            } else {
                Text("The agent plays here while it trains.")
                    .foregroundStyle(.gray)
            }
        }
        .aspectRatio(1.5, contentMode: .fit)
        .clipShape(.rect(cornerRadius: 16))
        .overlay {
            RoundedRectangle(cornerRadius: 16)
                .strokeBorder(.separator)
        }
        .accessibilityElement()
        .accessibilityLabel("The agent balancing a pole on a cart")
    }

    private var chart: some View {
        VStack(alignment: .leading) {
            Text("Mean score of the last 20 episodes")
                .font(.headline)
            Chart(trainer.progress) { point in
                LineMark(x: .value("Step", point.step), y: .value("Score", point.score))
            }
            .chartXScale(domain: 0...Trainer.totalSteps)
            .chartYScale(domain: 0...Trainer.maxScore)
            .chartXAxisLabel("Training steps")
        }
    }

    private var button: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let errorMessage = trainer.errorMessage {
                Text(errorMessage)
                    .font(.callout)
                    .foregroundStyle(.red)
            }
            Button {
                trainer.isTraining ? trainer.stop() : trainer.start()
            } label: {
                Text(trainer.isTraining ? "Stop" : "Train a new agent")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
    }
}

#Preview {
    ContentView()
}
