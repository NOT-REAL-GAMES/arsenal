[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    RWStructuredBuffer<uint> destination = ResourceDescriptorHeap[0];
    destination[0] = 0x4152534e;
}
