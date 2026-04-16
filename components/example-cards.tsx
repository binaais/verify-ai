"use client"

import { Card, CardContent } from "@/components/ui/card"
import { CheckCircle, XCircle } from "lucide-react"

interface ExampleCardProps {
  type: "real" | "fake"
  text: string
  onClick: () => void
}

function ExampleCard({ type, text, onClick }: ExampleCardProps) {
  const isReal = type === "real"
  
  return (
    <Card 
      className={`cursor-pointer transition-all hover:scale-[1.02] border-border/50 ${
        isReal 
          ? "hover:border-[oklch(0.75_0.18_145/0.5)]" 
          : "hover:border-destructive/50"
      }`}
      onClick={onClick}
    >
      <CardContent className="p-4">
        <div className="flex items-start gap-3">
          {isReal ? (
            <CheckCircle className="size-5 text-[oklch(0.75_0.18_145)] shrink-0 mt-0.5" />
          ) : (
            <XCircle className="size-5 text-destructive shrink-0 mt-0.5" />
          )}
          <div className="flex-1 min-w-0">
            <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
              isReal 
                ? "bg-[oklch(0.75_0.18_145/0.15)] text-[oklch(0.75_0.18_145)]" 
                : "bg-destructive/15 text-destructive"
            }`}>
              {isReal ? "Credible Example" : "Fake Example"}
            </span>
            <p className="text-sm text-muted-foreground mt-2 line-clamp-3">
              {text}
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

interface ExampleCardsProps {
  onSelectExample: (text: string) => void
}

export function ExampleCards({ onSelectExample }: ExampleCardsProps) {
  const examples = [
    {
      type: "real" as const,
      text: "According to a study published in Nature, researchers have found that regular exercise can improve cognitive function in adults over 50. The study, conducted over 12 months with 500 participants, showed a 15% improvement in memory tests."
    },
    {
      type: "fake" as const,
      text: "BREAKING!!! You WON'T BELIEVE what scientists discovered about THIS common food! Doctors HATE this one simple trick that will change your life FOREVER! Click NOW before it's too late!!!"
    },
    {
      type: "real" as const,
      text: "The Federal Reserve announced today that it would maintain interest rates at current levels, citing moderate economic growth and stable inflation. Fed Chair stated that the committee will continue to monitor economic indicators before making future adjustments."
    },
    {
      type: "fake" as const,
      text: "SHOCKING: Secret government documents LEAKED reveal the TRUTH they don't want you to know! This is URGENT and will be DELETED soon! Share before they take it down! MILLIONS are being DECEIVED!!!"
    }
  ]

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-medium text-muted-foreground">Try an example</h3>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {examples.map((example, index) => (
          <ExampleCard
            key={index}
            type={example.type}
            text={example.text}
            onClick={() => onSelectExample(example.text)}
          />
        ))}
      </div>
    </div>
  )
}
