import type { Metadata, Viewport } from 'next';
import Navbar from '@/components/Navbar';
import Footer from '@/components/Footer';
import './globals.css';

export const metadata: Metadata = {
  title: 'CapacityBench — Deployment settings, latency and cost',
  description: 'An interactive demonstration of how GPU, batching and scaling settings affect simulated latency and cost, with results from the CapacityBench AI agent evaluation.',
};

export const viewport: Viewport = { themeColor: '#0c1110' };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <a className="skip" href="#challenge">Skip to the simulator</a>
        <Navbar />
        {children}
        <Footer />
      </body>
    </html>
  );
}
