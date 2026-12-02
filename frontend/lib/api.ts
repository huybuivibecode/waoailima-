import { useQuery } from "@tanstack/react-query";

export async function request(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`/api/${path}`, init);
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(typeof result.detail === "string" ? result.detail : `Yêu cầu thất bại (${response.status}).`);
  }
  return response;
}

export function useApi<T>(path: string) {
  return useQuery<T>({
    queryKey: [path],
    queryFn: async ({ signal }) => (await request(path, { signal })).json(),
    staleTime: 30_000,
    retry: false,
  });
}
