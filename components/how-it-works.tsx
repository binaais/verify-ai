import { FileText, Cpu, BarChart3, Shield } from "lucide-react"

const steps = [
  {
    icon: FileText,
    title: "Input Text",
    description: "Paste any news article, social media post, or text content you want to verify"
  },
  {
    icon: Cpu,
    title: "AI Analysis",
    description: "Our ML model analyzes linguistic patterns, sentiment, and structural indicators"
  },
  {
    icon: BarChart3,
    title: "Pattern Detection",
    description: "Multiple detection algorithms identify common misinformation characteristics"
  },
  {
    icon: Shield,
    title: "Credibility Score",
    description: "Receive a detailed breakdown with confidence levels and specific indicators"
  }
]

export function HowItWorks() {
  return (
    <section className="py-16 border-t border-border/50">
      <div className="max-w-4xl mx-auto px-4">
        <div className="text-center mb-12">
          <h2 className="text-2xl font-bold mb-2">How It Works</h2>
          <p className="text-muted-foreground">
            Our AI-powered analysis examines multiple factors to assess credibility
          </p>
        </div>
        <div className="grid gap-8 md:grid-cols-4">
          {steps.map((step, index) => (
            <div key={index} className="flex flex-col items-center text-center">
              <div className="relative mb-4">
                <div className="size-14 rounded-full bg-secondary flex items-center justify-center">
                  <step.icon className="size-6 text-primary" />
                </div>
                <span className="absolute -top-1 -right-1 size-6 rounded-full bg-primary text-primary-foreground text-xs font-bold flex items-center justify-center">
                  {index + 1}
                </span>
              </div>
              <h3 className="font-semibold mb-2">{step.title}</h3>
              <p className="text-sm text-muted-foreground">{step.description}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
