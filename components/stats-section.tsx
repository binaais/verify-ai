const stats = [
  {
    value: "94%",
    label: "Detection Accuracy",
    description: "On benchmark datasets"
  },
  {
    value: "500K+",
    label: "Articles Analyzed",
    description: "And counting"
  },
  {
    value: "<2s",
    label: "Analysis Time",
    description: "Real-time results"
  },
  {
    value: "15+",
    label: "Detection Patterns",
    description: "Misinformation indicators"
  }
]

export function StatsSection() {
  return (
    <section className="py-12 border-y border-border/50 bg-secondary/30">
      <div className="max-w-5xl mx-auto px-4">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          {stats.map((stat, index) => (
            <div key={index} className="text-center">
              <div className="text-3xl font-bold text-primary mb-1">{stat.value}</div>
              <div className="font-medium text-sm">{stat.label}</div>
              <div className="text-xs text-muted-foreground">{stat.description}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
