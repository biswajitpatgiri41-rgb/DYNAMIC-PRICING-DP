import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dynamic Pricing — DP | Phase 7 Research Console",
  description: "Research-grade demand, elasticity, support and scenario analytics.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `(function(){try{var t=localStorage.getItem("dp-theme");var m=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=t==="light"||t==="dark"?t:m;var x=localStorage.getItem("dp_motion");document.documentElement.dataset.motion=x==="subtle"||x==="reduced"||x==="full"?x:(matchMedia("(prefers-reduced-motion: reduce)").matches?"reduced":"full");}catch(e){}})();`,
          }}
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
